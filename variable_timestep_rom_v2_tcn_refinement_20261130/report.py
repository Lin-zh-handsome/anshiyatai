"""Plot and report the frozen TCN comparison without fitting."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/variable_timestep_rom_v2_tcn_refinement_20261130"
font=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"axes.unicode_minus":False,"font.size":11})
def read(name):
    with (OUT/name).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def title(ax,s): ax.set_title(s,fontproperties=font)
def label(ax,x,y):ax.set_xlabel(x,fontproperties=font);ax.set_ylabel(y,fontproperties=font)
rows=read("summary.csv")
selection=json.loads((OUT/"selection.json").read_text())
selected=selection["selected"]
names={"previous_tcn":"原加权 TCN","continuation":"普通继续训练","span_weighted":"跨度加权训练"}
fig,ax=plt.subplots(figsize=(8,4.3))
for m in names:
    r=[r for r in rows if r["method"]==m]
    x=[int(a["step_ms"]) for a in r];y=[float(a["relative_l2"])*100 for a in r]
    ax.plot(x,y,"o-",label=names[m])
ax.set_xticks(range(1,9))
for t in (3,5,7):ax.axvspan(t-.17,t+.17,color="orange",alpha=.13)
title(ax,"TCN 单步预测误差与预测跨度")
label(ax,"预测跨度 毫秒  淡橙色为未见跨度","全场相对 L2 误差 百分比")
ax.legend(prop=font);ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(OUT/"span_errors.png",dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.3))
for m in ("continuation","span_weighted"):
    r=read(m+"_training.csv")
    ax.plot([int(a["epoch"]) for a in r],[float(a["seen_macro_relative_l2"])*100 for a in r],label=names[m])
title(ax,"训练监控 只使用已见跨度")
label(ax,"本次继续训练轮数","已见跨度平均低维相对误差 百分比")
ax.legend(prop=font);ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(OUT/"training.png",dpi=180);plt.close(fig)
node=read("key_node.csv")
fig,axes=plt.subplots(3,1,figsize=(9,7),sharex=True)
for ax,c in zip(axes,("dx","dy","dz")):
    original=[r for r in node if r["method"]=="previous_tcn" and r["step_ms"]=="5"]
    new=[r for r in node if r["method"]==selected and r["step_ms"]=="5"]
    t=[int(a["target_ms"]) for a in original]
    ax.plot(t,[float(a[c+"_true"]) for a in original],"k-",lw=1.5,label="有限元真值")
    ax.plot(t,[float(a[c]) for a in original],":",label=names["previous_tcn"])
    ax.plot(t,[float(a[c]) for a in new],"--",label=names[selected])
    ax.set_ylabel(c.upper());ax.grid(alpha=.2)
axes[0].legend(prop=font,ncol=3);title(axes[0],"节点 56877 直接预测 5 毫秒后的位移")
axes[-1].set_xlabel("目标时刻 毫秒",fontproperties=font)
fig.tight_layout();fig.savefig(OUT/"node56877_5ms.png",dpi=180);plt.close(fig)
by={(int(r["step_ms"]),r["method"]):r for r in rows}
avg={m:np.mean([float(by[s,m]["relative_l2"]) for s in (3,5,7)]) for m in names}
lines=["# TCN 时间步长内插训练优化","",
"本次实际完成两个 TCN 继续训练实验。保持 8 阶 POD、4 帧历史、两层 32 通道条件 TCN、真实历史与已知载荷、单次直接预测。训练跨度仍为 1、2、4、6、8 毫秒。没有使用岭回归。","",
"## 改进与对照","",
"从原全场误差加权 TCN 的最佳权重开始，以较小学习率继续训练 1200 轮。普通继续训练保持各跨度等权；跨度加权版本按训练开始时已见跨度的相对误差设定固定权重，限制在初始比值的 0.5 至 2 倍范围并归一化。两组使用相同初始化、训练预算、优化器与学习率。只按已见跨度的平均低维相对误差选择权重及版本，冻结后复评 3、5、7 毫秒。","",
"| 未见跨度 | 原加权 TCN | 普通继续训练 | 跨度加权训练 |","|---:|---:|---:|---:|"]
for s in (3,5,7):
    lines.append("| %d 毫秒 | %s |"%(s," | ".join("%.5f%%"%(float(by[s,m]["relative_l2"])*100) for m in names)))
lines.extend(["| 平均 | "+" | ".join("%.5f%%"%(avg[m]*100) for m in names)+" |","",
"验证选定版本为 **%s**。原模型平均误差 %.5f%%，选定模型 %.5f%%，相对误差降幅 %.2f%%。"%(names[selected],avg["previous_tcn"]*100,avg[selected]*100,(1-avg[selected]/avg["previous_tcn"])*100),"",
"普通继续训练的结果用于区分额外训练预算与跨度加权的贡献。选型遵循训练跨度监控；若普通继续训练更好，应采用对照组并明确跨度加权没有额外收益。","",
"本次是单工况同轨迹预测跨度内插的后续复评，全部 101 帧参与既有 POD 拟合，3、5、7 毫秒窗口此前已分析。没有多步训练或递推评测，也不代表新的有限元积分步长或新工况泛化。","",
"数据、POD 基、权重与完整原始产物保存在服务器。CSV 统计所有窗口、节点及三向位移的全场误差，包含 POD 截断残差。计时仅为 CPU 上低维 TCN 单次前向，不含 POD 编解码。","",
"图表：span_errors.png、training.png、node56877_5ms.png。"])
(OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
print("\n".join(lines[:20]))
