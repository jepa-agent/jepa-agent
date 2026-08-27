"""Image transforms applied to visual observations before encoding."""

from torchvision import transforms


def default_transform(img_size: int = 224) -> transforms.Compose:
    """Resize -> center crop -> normalize to [-1, 1].

    ``antialias=True`` is pinned explicitly so encoder inputs stay pixel-stable
    across torchvision versions.
    """
    return transforms.Compose(
        [
            transforms.Resize(img_size, antialias=True),
            transforms.CenterCrop(img_size),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )
