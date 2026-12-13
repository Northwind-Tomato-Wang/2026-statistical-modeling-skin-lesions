import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, RandomSampler
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50
from tqdm import tqdm

from .data import Images, split_samples
from .evaluation import save_split, write_binary, write_json


class ResNetImages(Dataset):
    def __init__(self, samples, root, transform):
        self.samples = samples
        self.root = root
        self.transform = transform
        self.images = None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        if self.images is None:
            self.images = Images(self.root, "isic").__enter__()
        sample = self.samples[index]
        return self.transform(self.images.read(sample)), sample.label

    def close(self):
        if self.images is not None:
            self.images.__exit__(None, None, None)
            self.images = None


def evaluate_resnet(args, samples, classes, output, device):
    train, test = split_samples(samples, args.protocol, args.seed)
    labels = np.array([s.label for s in samples])
    torch.manual_seed(args.seed)
    weights = ResNet50_Weights.IMAGENET1K_V1
    preprocess = weights.transforms()
    transform = transforms.Compose(
        [
            transforms.Resize(preprocess.resize_size, interpolation=preprocess.interpolation),
            transforms.CenterCrop(preprocess.crop_size),
            transforms.PILToTensor(),
        ]
    )
    model = resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)
    use_cuda = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16
    if use_cuda:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.benchmark_limit = 3
        torch.backends.cudnn.allow_tf32 = True
    layout = torch.channels_last if use_cuda else torch.contiguous_format
    model.to(device, memory_format=layout)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(
            len(train) / (2 * np.bincount(labels[train])), dtype=torch.float32, device=device
        )
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, fused=use_cuda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and amp_dtype == torch.float16)
    mean = torch.tensor(preprocess.mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(preprocess.std, device=device).view(1, 3, 1, 1)

    def normalized(pixels):
        pixels = pixels.to(device, memory_format=layout, non_blocking=use_cuda).float()
        return pixels.div_(255).sub_(mean).div_(std)

    checkpoint = output / "training_checkpoint.pt"
    history = []
    start_epoch = 0
    signature = {
        "data": str(args.data.resolve()),
        "protocol": args.protocol,
        "seed": args.seed,
        "sample_seed": args.sample_seed,
        "limit": args.limit,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "device": str(device),
        "amp_dtype": str(amp_dtype) if use_cuda else None,
    }
    if args.resume:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if state["signature"] != signature:
            raise ValueError(
                "Resume requires the original dataset, split, batch size, learning rate and precision"
            )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"]
        history = state["history"]
        if start_epoch > args.epochs:
            raise ValueError("Requested epoch count is lower than the saved checkpoint")

    save_split(args, samples, classes, train, test, output)
    hardware = torch.cuda.get_device_name(device) if use_cuda else str(device)
    write_json(
        output / "hardware.json",
        {
            "device": hardware,
            "cuda": torch.version.cuda if use_cuda else None,
            "amp_dtype": str(amp_dtype) if use_cuda else None,
            "fused_adam": use_cuda,
        },
    )
    print(
        f"ResNet50 on {hardware}, training dtype {amp_dtype if use_cuda else torch.float32}", flush=True
    )
    train_data = ResNetImages([samples[i] for i in train], args.data, transform)
    test_data = ResNetImages([samples[i] for i in test], args.data, transform)
    loading = {"batch_size": args.batch_size, "num_workers": args.workers, "pin_memory": use_cuda}
    try:
        sampler_rng = torch.Generator()
        sampler = RandomSampler(train_data, generator=sampler_rng)
        loader = DataLoader(train_data, sampler=sampler, persistent_workers=args.workers > 0, **loading)
        for epoch in range(start_epoch, args.epochs):
            sampler_rng.manual_seed(args.seed + epoch)
            model.train()
            start = time.perf_counter()
            loss_total = torch.zeros((), device=device)
            if use_cuda:
                torch.cuda.reset_peak_memory_stats(device)
            for pixels, target in tqdm(
                loader, desc=f"ResNet50 epoch {epoch + 1}/{args.epochs}", mininterval=15, ascii=True
            ):
                pixels = normalized(pixels)
                target = target.to(device, non_blocking=use_cuda)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                    loss = criterion(model(pixels), target)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                loss_total += loss.detach() * len(target)
            mean_loss = loss_total.item() / len(train_data)
            seconds = time.perf_counter() - start
            record = {
                "epoch": epoch + 1,
                "train_loss": mean_loss,
                "seconds": seconds,
                "images_per_second": len(train_data) / seconds,
                "peak_cuda_mib": round(torch.cuda.max_memory_allocated(device) / 1024**2)
                if use_cuda
                else None,
            }
            if not np.isfinite(mean_loss):
                raise RuntimeError(f"ResNet50 training loss is not finite at epoch {epoch + 1}")
            history.append(record)
            staged = checkpoint.with_suffix(".tmp")
            torch.save(
                {
                    "epoch": epoch + 1,
                    "signature": signature,
                    "history": history,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                },
                staged,
            )
            staged.replace(checkpoint)
            write_json(output / "training_history.json", history)
            print(
                f"Epoch {epoch + 1} saved, {record['images_per_second']:.1f} images/s, loss {mean_loss:.4f}",
                flush=True,
            )
        model.eval()
        scores = []
        with torch.inference_mode():
            for pixels, _ in tqdm(
                DataLoader(test_data, **loading), desc="ResNet50 test", mininterval=10, ascii=True
            ):
                scores.extend(model(normalized(pixels)).softmax(dim=1)[:, 1].cpu().tolist())
    finally:
        train_data.close()
        test_data.close()
    torch.save(model.state_dict(), output / "resnet50.pt")
    return write_binary(args, samples, train, test, labels, {"ResNet50": np.array(scores)}, output)
