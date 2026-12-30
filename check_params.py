from model import MambaSynthCore, count_parameters


def count_module_params(model, name_filter):
    total = 0
    for n, p in model.named_parameters():
        if name_filter in n and p.requires_grad:
            total += p.numel()
    return total


if __name__ == "__main__":
    for d in [40, 48]:
        model = MambaSynthCore(embed_dim=d)
        total = count_parameters(model)
        wes_total = count_module_params(model, "gamma_")
        cbam_total = count_module_params(model, "cbam")
        print(f"\n{'='*60}")
        print(f" MambaSynthCore (embed_dim={d})")
        print(f"{'='*60}")
        print(f" Total parameters      : {total:,} ({total/1e6:.4f}M)")
        print(f" WES learnable gains   : {wes_total:,} ({wes_total/1e6:.6f}M)")
        print(f" CBAM attention        : {cbam_total:,} ({cbam_total/1e6:.4f}M)")
