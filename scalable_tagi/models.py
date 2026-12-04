"""Clean 1-to-1 Scalable TAGI model builders for Vision (ResNet-18) and LM (GPT-2)."""

import pytagi
from pytagi.nn import (
    AvgPool2d,
    BatchNorm2d,
    ClosedFormSoftmax,
    Conv2d,
    Embedding,
    LayerBlock,
    Linear,
    MixtureReLU,
    MultiheadAttention,
    ReLU,
    Remax,
    ResNetBlock,
    RMSNorm,
    Sequential,
)

ACTS = {
    "mixture_relu": MixtureReLU,
    "relu": ReLU,
}


def build_resnet18(
    dataset: str,
    num_classes: int,
    g: float = 1.0,
    g_norm: float = 0.1,
    g_head: float = 1.0,
    act: str = "mixture_relu",
    head: str = "mm_softmax",
    seed: int = 0,
) -> Sequential:
    """Canonical He et al. (2016) ResNet-18 with constant-NSR Gaussian prior (Eq. 7)."""
    pytagi.manual_seed(seed)
    act_cls = ACTS[act]

    def bn(c: int):
        return BatchNorm2d(c, gain_weight=g_norm, gain_bias=g_norm)

    def cba(
        cin: int,
        cout: int,
        k: int,
        stride: int = 1,
        padding: int = 1,
        padding_type: int = 1,
        with_act: bool = True,
    ):
        conv = Conv2d(
            cin,
            cout,
            k,
            bias=False,
            stride=stride,
            padding=padding,
            padding_type=padding_type,
            gain_weight=g,
            gain_bias=g,
        )
        return [conv, bn(cout), act_cls()] if with_act else [conv, bn(cout)]

    def block(cin: int, cout: int, down: bool = False):
        first = (
            cba(cin, cout, 3, stride=2, padding=1, padding_type=3, with_act=True)
            if down
            else cba(cin, cout, 3, stride=1, padding=1, padding_type=1, with_act=True)
        )
        second = cba(cout, cout, 3, stride=1, padding=1, padding_type=1, with_act=False)
        main = LayerBlock(*first, *second)
        if not down:
            res = [ResNetBlock(main)]
        else:
            sc = LayerBlock(
                Conv2d(
                    cin,
                    cout,
                    1,
                    bias=False,
                    stride=2,
                    padding=0,
                    padding_type=3,
                    gain_weight=g,
                ),
                bn(cout),
            )
            res = [ResNetBlock(main, sc)]
        res.append(act_cls())
        return res

    if dataset in ("cifar10", "cifar100"):
        c0 = Conv2d(
            3, 64, 3, bias=False, stride=1, padding=1, in_width=32, in_height=32, gain_weight=g
        )
        stem = [c0, bn(64), act_cls()]
        pool_k = 4
    elif dataset == "tinyimagenet":
        c0 = Conv2d(
            3, 64, 3, bias=False, stride=1, padding=1, in_width=64, in_height=64, gain_weight=g
        )
        stem = [c0, bn(64), act_cls()]
        pool_k = 8
    elif dataset == "imagenet":
        c0 = Conv2d(
            3, 64, 6, bias=False, stride=2, padding=2, in_width=224, in_height=224, gain_weight=g
        )
        stem = [c0, bn(64), act_cls(), AvgPool2d(3, stride=2, padding=1, padding_type=2)]
        pool_k = 7
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    layers = []
    for cin, cout, down in (
        (64, 64, False),
        (64, 64, False),
        (64, 128, True),
        (128, 128, False),
        (128, 256, True),
        (256, 256, False),
        (256, 512, True),
        (512, 512, False),
    ):
        layers += block(cin, cout, down)

    tail = [
        AvgPool2d(pool_k),
        Linear(512, num_classes, bias=True, gain_weight=g_head, gain_bias=g_head),
    ]
    if head == "mm_softmax":
        tail.append(ClosedFormSoftmax())
    elif head == "remax":
        tail.append(Remax())
    elif head != "linear":
        raise ValueError(f"Unknown head: {head}")

    return Sequential(*stem, *layers, *tail)


def build_gpt2(
    vocab_size: int = 50257,
    num_layers: int = 4,
    embed_dim: int = 768,
    num_heads: int = 8,
    ffn_hidden: int = 1024,
    seq_len: int = 64,
    g: float = 0.5,
    g_norm: float = 0.5,
    g_head: float = 1.0,
    embed_scale: float = 0.15,
    act: str = "relu",
    head_bias: bool = True,
    seed: int = 44,
) -> Sequential:
    """Pre-RMSNorm causal Transformer (GPT-2) with constant-NSR Gaussian prior."""
    pytagi.manual_seed(seed)
    act_cls = ACTS[act]
    layers = [
        Embedding(vocab_size, embed_dim, input_size=seq_len, scale=embed_scale),
    ]
    for _ in range(num_layers):
        layers.append(
            ResNetBlock(
                LayerBlock(
                    RMSNorm([embed_dim], gain_w=g_norm),
                    MultiheadAttention(
                        embed_dim=embed_dim,
                        num_heads=num_heads,
                        seq_len=seq_len,
                        bias=False,
                        gain_weight=g,
                        init_method="He",
                        use_rope=True,
                        use_causal_mask=True,
                        center_score_delta=False,
                    ),
                    Linear(embed_dim, embed_dim, bias=False, gain_weight=g),
                )
            )
        )
        layers.append(
            ResNetBlock(
                LayerBlock(
                    RMSNorm([embed_dim], gain_w=g_norm),
                    Linear(embed_dim, ffn_hidden, bias=False, gain_weight=g),
                    act_cls(),
                    Linear(ffn_hidden, ffn_hidden, bias=False, gain_weight=g),
                    act_cls(),
                    Linear(ffn_hidden, embed_dim, bias=False, gain_weight=g),
                )
            )
        )
    layers.append(RMSNorm([embed_dim], gain_w=g_norm))
    layers.append(
        Linear(
            embed_dim,
            vocab_size,
            bias=head_bias,
            gain_weight=g_head,
            gain_bias=g_head,
        )
    )
    layers.append(ClosedFormSoftmax())
    return Sequential(*layers)
