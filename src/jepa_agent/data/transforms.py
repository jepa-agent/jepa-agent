"""Image transforms applied to visual observations before encoding."""

from torchvision import transforms


def default_transform(img_size: int = 224) -> transforms.Compose:
    """Resize -> center crop -> normalize to [-1, 1].

    ``antialias=True`` is pinned explicitly so encoder inputs stay pixel-stable
    across torchvision versions. Every channel is normalized alike, so frames of
    several camera views stacked on the channel axis need no other transform.
    """
    return transforms.Compose(
        [
            transforms.Resize(img_size, antialias=True),
            transforms.CenterCrop(img_size),
            transforms.Normalize(0.5, 0.5),
        ]
    )
