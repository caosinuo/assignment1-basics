"""从单次 train.py 运行绘制实际耗时曲线，保留所有验证点，不裁剪超时记录。"""
import argparse
import json
from pathlib import Path


def render(folder:Path):
    settings = json.loads((folder/"config.json").read_text())
    metrics = [json.loads(line) for line in (folder/"metrics.jsonl").read_text().splitlines() if line.strip()]
    points = [r for r in metrics if "val_loss" in r]
    if not points:
        raise ValueError("未找到验证记录")
    last = points[-1]
    x_max = max(last["wall_s"]/60, 1/60)
    y_min = min(r["val_loss"] for r in points)
    y_max = max(r["val_loss"] for r in points)
    pad = max((y_max-y_min)*0.09, 0.01)
    y_min -= pad
    y_max += pad
    def convert(r):
        x = 80 + 696*r["wall_s"]/60/x_max
        y = 354 - 258*(r["val_loss"]-y_min)/(y_max-y_min)
        return f"{x:.2f},{y:.2f}"
    coords = " ".join(map(convert,points))
    x,y = convert(last).split(",")
    desc = f"Step {last['step']:,}  /  Last validation loss {last['val_loss']:.5f}  /  {last['wall_s']:.2f} s"
    title = "Validation loss by wall time" + (" (resumed segment)" if settings.get("resume") else "")
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="820" height="430" viewBox="0 0 820 430">',
             '<rect width="820" height="430" fill="white"/><g fill="#172e42" font-family="sans-serif" font-size="13">',
             f'<text x="26" y="38" font-weight="bold" font-size="23">{title}</text>',
             f'<text x="26" y="65" font-size="16">{desc}</text>']
    for i in range(6):
        tx,ty = 80+i*696/5,354-i*258/5
        lines += [f'<path d="M80 {ty} H776" stroke="#d3dfe4"/>',
                  f'<text x="69" y="{ty+5}" text-anchor="end">{y_min+i*(y_max-y_min)/5:.3f}</text>',
                  f'<text x="{tx}" y="378" text-anchor="middle">{i*x_max/5:.3f}</text>']
    lines += [f'<polyline fill="none" stroke="#08766a" stroke-width="2.5" points="{coords}"/>',
              f'<circle cx="{x}" cy="{y}" r="4.5" fill="#08766a"/>',
              '<text x="428" y="411" text-anchor="middle">Wall time (min) from train() start to each evaluation</text></g></svg>']
    with (folder/"validation-wall.svg").open("x",encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(desc)
    if (last["step"] != metrics[-1]["step"] or not (folder/f"step_{last['step']:06d}.pt").is_file()):
        print("最后一次验证与最终存档未对齐，请核查运行状态。")
    if last["wall_s"] >= 2700:
        print("验证点已达到或超过 45 分钟。")
    print("横轴不含解释器启动和最终存盘。总时长另看外部计时。")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder)
