"""Clean ResNet-18 (s1sp) architectures for CIFAR-10/100, TinyImageNet-200, and ImageNet-1k."""

import pytagi
from pytagi.nn import (
    AvgPool2d,
    BatchNorm2d,
    ClosedFormSoftmax,
    Conv2d,
    LayerBlock,
    Linear,
    MixtureReLU,
    ReLU,
    Remax,
    ResNetBlock,
    Sequential,
)

ACTS = {
    "mixture_relu": MixtureReLU,
    "relu": ReLU,
}


def build_resnet18(
    dataset: str,
    num_classes: int,
    gain: float = 0.1,
    act: str = "mixture_relu",
    head: str = "cfsoftmax",
    seed: int = 0,
) -> Sequential:
    """Build s1sp ResNet-18 (Conv -> act -> BN, 1x1/s2 sympad shortcuts, zero HRC tree)."""
    pytagi.manual_seed(seed)
    act_cls = ACTS[act]

    def bn(c: int):
        return BatchNorm2d(c, gain_weight=gain, gain_bias=gain)

    def cba(cin: int, cout: int, k: int, stride: int = 1, padding: int = 1, padding_type: int = 1):
        return [
            Conv2d(
                cin, cout, k, bias=False, stride=stride, padding=padding,
                padding_type=padding_type, gain_weight=gain, gain_bias=gain,
            ),
            act_cls(),
            bn(cout),
        ]

    def block(cin: int, cout: int, down: bool = False):
        first = cba(cin, cout, 3, 2, 1, 3) if down else cba(cin, cout, 3)
        main = LayerBlock(*first, *cba(cout, cout, 3))
        if not down:
            return [ResNetBlock(main)]
        sc = LayerBlock(
            Conv2d(cin, cout, 1, bias=False, stride=2, padding=0, padding_type=3, gain_weight=gain),
            bn(cout),
        )
        return [ResNetBlock(main, sc)]

    if dataset in ("cifar10", "cifar100"):
        stem = [
            Conv2d(3, 64, 3, bias=False, stride=1, padding=1, in_width=32, in_height=32, gain_weight=gain),
            act_cls(),
            bn(64),
        ]
        pool_k = 4
    elif dataset == "tinyimagenet":
        stem = [
            Conv2d(3, 64, 3, bias=False, stride=1, padding=1, in_width=64, in_height=64, gain_weight=gain),
            act_cls(),
            bn(64),
        ]
        pool_k = 8
    elif dataset == "imagenet":
        stem = [
            Conv2d(3, 64, 6, bias=False, stride=2, padding=2, in_width=224, in_height=224, gain_weight=gain),
            act_cls(),
            bn(64),
            AvgPool2d(3, stride=2, padding=1, padding_type=2),
        ]
        pool_k = 7
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    layers = []
    for cin, cout, down in (
        (64, 64, False), (64, 64, False),
        (64, 128, True), (128, 128, False),
        (128, 256, True), (256, 256, False),
        (256, 512, True), (512, 512, False),
    ):
        layers += block(cin, cout, down)

    tail = [
        AvgPool2d(pool_k),
        Linear(512, num_classes, gain_weight=gain, gain_bias=gain),
    ]
    if head == "cfsoftmax":
        tail.append(ClosedFormSoftmax())
    elif head == "remax":
        tail.append(Remax())
    elif head != "linear":
        raise ValueError(f"Unknown head: {head}")

    return Sequential(*stem, *layers, *tail)
