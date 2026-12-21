"""Print the portable torch 2.15.0 StepLR fixture. No libm-dependent rates.

    uv run --no-project --with torch==2.15.0 python test/python/fixtures/lr_scheduler/generate.py
"""

import json

import torch


def main():
    assert torch.__version__.split("+")[0] == "2.15.0"
    groups = [{"params": [torch.zeros(1)], "lr": lr} for lr in (0.1, 0.03)]
    opt = torch.optim.SGD(groups, lr=1.0)
    schedule = torch.optim.lr_scheduler.StepLR(opt, step_size=3, gamma=0.9)
    for epoch in range(11):
        if epoch == 4:
            opt.param_groups[1]["lr"] = 0.017
        used = [g["lr"].hex() for g in opt.param_groups]
        print(json.dumps(used))
        opt.step()
        schedule.step()


if __name__ == "__main__":
    main()
