"""Clean ResNet-18 architectures for CIFAR-10/100, TinyImageNet-200, and ImageNet-1k."""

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
    bn_gain: float = -1.0,
    head_gain: float = -1.0,
    act: str = "mixture_relu",
    head: str = "cfsoftmax",
    layout: str = "s1sp",
    seed: int = 0,
) -> Sequential:
    """Build ResNet-18: layout='s1sp' (Conv->act->BN) or layout='std' (canonical He et al., 2016 Conv->BN->act + post-res act)."""
    pytagi.manual_seed(seed)
    act_cls = ACTS[act]
    bg = gain if bn_gain < 0 else bn_gain
    hg = gain if head_gain < 0 else head_gain
    is_std = (layout == "std")
    if layout not in ("s1sp", "std"):
        raise ValueError(f"Unknown layout: {layout}")

    def bn(c: int):
        return BatchNorm2d(c, gain_weight=bg, gain_bias=bg)

    def cba(cin: int, cout: int, k: int, stride: int = 1, padding: int = 1, padding_type: int = 1, with_act: bool = True):
        conv = Conv2d(
            cin, cout, k, bias=False, stride=stride, padding=padding,
            padding_type=padding_type, gain_weight=gain, gain_bias=gain,
        )
        if is_std:
            return [conv, bn(cout), act_cls()] if with_act else [conv, bn(cout)]
        return [conv, act_cls(), bn(cout)] if with_act else [conv, bn(cout)]

    def block(cin: int, cout: int, down: bool = False):
        first = cba(cin, cout, 3, 2, 1, 3, with_act=True) if down else cba(cin, cout, 3, with_act=True)
        second = cba(cout, cout, 3, with_act=(not is_std))
        main = LayerBlock(*first, *second)
        if not down:
            res = [ResNetBlock(main)]
        else:
            sc = LayerBlock(
                Conv2d(cin, cout, 1, bias=False, stride=2, padding=0, padding_type=3, gain_weight=gain),
                bn(cout),
            )
            res = [ResNetBlock(main, sc)]
        if is_std:
            res.append(act_cls())
        return res

    if dataset in ("cifar10", "cifar100"):
        c0 = Conv2d(3, 64, 3, bias=False, stride=1, padding=1, in_width=32, in_height=32, gain_weight=gain)
        stem = [c0, bn(64), act_cls()] if is_std else [c0, act_cls(), bn(64)]
        pool_k = 4
    elif dataset == "tinyimagenet":
        c0 = Conv2d(3, 64, 3, bias=False, stride=1, padding=1, in_width=64, in_height=64, gain_weight=gain)
        stem = [c0, bn(64), act_cls()] if is_std else [c0, act_cls(), bn(64)]
        pool_k = 8
    elif dataset == "imagenet":
        c0 = Conv2d(3, 64, 6, bias=False, stride=2, padding=2, in_width=224, in_height=224, gain_weight=gain)
        stem = ([c0, bn(64), act_cls()] if is_std else [c0, act_cls(), bn(64)]) + [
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
        Linear(512, num_classes, gain_weight=hg, gain_bias=hg),
    ]
    if head == "cfsoftmax":
        tail.append(ClosedFormSoftmax())
    elif head == "remax":
        tail.append(Remax())
    elif head != "linear":
        raise ValueError(f"Unknown head: {head}")

    return Sequential(*stem, *layers, *tail)
