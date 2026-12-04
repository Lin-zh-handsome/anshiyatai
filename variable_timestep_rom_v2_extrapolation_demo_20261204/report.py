"""Create three small figures and a factual extrapolation report."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/variable_timestep_rom_v2_extrapolation_demo_20261204"
FONT=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams["axes.unicode_minus"]=False
def read(name):
    with (OUT/name).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
rows=read("summary.csv");common=read("common_anchor_summary.csv")
by={(int(r["step_ms"]),r["method"]):r for r in rows}
fig,ax=plt.subplots(figsize=(8,4.6))
r=[r for r in rows if r["method"]=="tcn"]
x=[int(a["step_ms"]) for a in r];y=[float(a["relative_l2"])*100 for a in r]
ax.axvspan(1,8,color="#dceaf0",alpha=.6,label="训练跨度范围")
ax.axvline(8,color="gray",ls="--")
ax.plot(x,y,"o-",color="#185d87",label="冻结 TCN")
for a,b in zip(x,y):ax.annotate("%.2f%%"%b,(a,b),xytext=(0,8),textcoords="offset points",ha="center",fontsize=9)
ax.set_xlim(2.4,12.8);ax.set_ylim(0,max(y)*1.18);ax.set_xticks(x)
ax.set_xlabel("预测跨度 毫秒",fontproperties=FONT);ax.set_ylabel("全场相对 L2 误差 百分比",fontproperties=FONT)
ax.set_title("TCN 从跨度内插到跨度外插",fontproperties=FONT)
ax.legend(prop=FONT,loc="upper left");ax.grid(alpha=.2);fig.tight_layout();fig.savefig(OUT/"span_extrapolation.png",dpi=170);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.5))
labels={"tcn":"TCN","hold":"状态保持","constant_velocity":"常速度"}
for i,method in enumerate(labels):
    ax.bar(np.arange(3)+(i-1)*.25,[float(by[s,method]["relative_l2"])*100 for s in (9,10,12)],.25,label=labels[method])
ax.set_xticks(np.arange(3),["9 毫秒","10 毫秒","12 毫秒"],fontproperties=FONT)
ax.set_ylabel("全场相对 L2 误差 百分比",fontproperties=FONT);ax.set_title("外插跨度与因果单步基线对比",fontproperties=FONT)
ax.legend(prop=FONT);ax.grid(axis="y",alpha=.2);fig.tight_layout();fig.savefig(OUT/"causal_baselines.png",dpi=170);plt.close(fig)
node=read("key_node.csv")
fig,axes=plt.subplots(3,1,figsize=(9,7),sharex=True)
r=[r for r in node if r["step_ms"]=="12" and r["method"]=="tcn"]
for ax,c in zip(axes,("dx","dy","dz")):
    ax.plot([int(a["target_ms"]) for a in r],[float(a[c+"_true"]) for a in r],"k-",label="有限元真值")
    ax.plot([int(a["target_ms"]) for a in r],[float(a[c]) for a in r],"--",label="TCN 直接外插 12 毫秒")
    ax.set_ylabel(c.upper());ax.grid(alpha=.2)
axes[0].set_title("节点 56877 的 12 毫秒外插预测",fontproperties=FONT)
axes[0].legend(prop=FONT);axes[-1].set_xlabel("目标时刻 毫秒",fontproperties=FONT)
fig.tight_layout();fig.savefig(OUT/"node56877_12ms.png",dpi=170);plt.close(fig)
lines=["# POD 与 TCN 单工况预测跨度外插演示","",
"本周完成冻结模型的跨度外插演示。沿用 8 阶 POD（本征正交分解）与两层 32 通道 TCN（时序卷积网络），不重新训练、不搜索超参数。训练见过 1、2、4、6、8 毫秒，本次直接预测范围外的 9、10、12 毫秒。","",
"## 实现了什么","",
"1. 扩展样本窗口与已知载荷汇总，使超过 8 毫秒时完整读取起点到目标的载荷；保留原模型参数和 8 毫秒归一化尺度。原范围内逐跨度与旧实现核对一致。",
"2. 目标之前及当前的最近 4 帧真实状态经过 POD 编码，结合已知载荷和目标跨度，一次 TCN 前向预测目标系数，再恢复全场位移。目标真实位移只用于评分。",
"3. 对全部合法窗口评分，另用相同 86 个起始时刻比较；与原始全场的状态保持、最近两帧常速度预测比较，并保存 POD 真值投影误差。",
"4. 保存 44–47 毫秒的相同历史直接预测 56、57、59 毫秒的三个完整位移场，分别对应 9、10、12 毫秒。","",
"## 全部合法窗口结果","",
"| 预测跨度 | 分组 | 窗口数 | TCN 相对 L2 | TCN RMSE | 状态保持相对 L2 | 常速度相对 L2 | POD 投影相对 L2 |",
"|---:|---|---:|---:|---:|---:|---:|---:|"]
for s in (3,5,7,8,9,10,12):
    r=by[s,"tcn"];label="外插" if s>8 else ("已见" if s==8 else "内插")
    lines.append("| %d 毫秒 | %s | %s | %.4f%% | %.6f | %.4f%% | %.4f%% | %.4f%% |"%(s,label,r["windows"],float(r["relative_l2"])*100,float(r["rmse"]),float(by[s,"hold"]["relative_l2"])*100,float(by[s,"constant_velocity"]["relative_l2"])*100,float(r["pod_relative_l2"])*100))
interp=np.mean([float(by[s,"tcn"]["relative_l2"]) for s in (3,5,7)])
extra=np.mean([float(by[s,"tcn"]["relative_l2"]) for s in (9,10,12)])
lines += ["","内插 3、5、7 毫秒的 TCN 相对 L2 平均为 %.4f%%，外插 9、10、12 毫秒平均为 %.4f%%。各跨度等权平均。"%(interp*100,extra*100),
"","## 相同起始时刻对比","","固定起始时刻为 3–88 毫秒，每个跨度 86 个窗口。","",
"| 外插跨度 | 窗口数 | TCN 相对 L2 | 常速度相对 L2 |","|---:|---:|---:|---:|"]
cb={(int(r["step_ms"]),r["method"]):r for r in common}
for s in (9,10,12):lines.append("| %d 毫秒 | 86 | %.4f%% | %.4f%% |"%(s,float(cb[s,"tcn"]["relative_l2"])*100,float(cb[s,"constant_velocity"]["relative_l2"])*100))
lines += ["","## 结果如何理解","",
"相对 L2 为全体窗口、节点和三向位移的误差欧氏范数与真值范数之比，越小越好。RMSE（均方根误差）沿用原始位移单位。summary.csv 另含 MAE（平均绝对误差）、最大节点向量误差、三向 RMSE 和峰值幅值及发生时刻误差。峰值是本次目标帧集合中的最大节点位移模长。",
"","本次只测试单工况同一条已学习轨迹上超出训练范围的预测跨度。全部 101 帧仍参与原 POD 和归一化，9–12 毫秒配对的目标帧可能在其他训练跨度出现；没有未见时间段、未见载荷工况或新轨迹测试。原始有限元采样始终为 1 毫秒，本实验不表示改变有限元求解器的积分步长。",
"","未根据外插结果重新选择模型、训练轮数或展示跨度；保留全部预先声明的跨度和全部合法窗口。模型表现无论好坏均按测量报告。",
"","## 文件与图表","",
"- protocol.json 与 checks.json：协议及必要正确性核对。",
"- summary.csv、common_anchor_summary.csv、per_frame.csv：整体和逐目标误差。",
"- window_mapping.csv：每个目标的 4 个真实历史时刻。",
"- key_node.csv：节点 56877 三向真值与预测。",
"- demo_displacement.npy、demo_mapping.npz：三帧完整预测及节点和时间映射，保存在服务器。",
"- predicted_pod_coefficients.npz：全部窗口的真实物理尺度预测系数，保存在服务器。",
"- span_extrapolation.png、causal_baselines.png、node56877_12ms.png：三张汇报图。",
"- timing.csv：CPU（中央处理器）上的 TCN 单次前向及含 POD 全场解码耗时；不含历史全场 POD 编码。"]
lines += ["", "## 本次结论", "", "外插 9、10、12 毫秒的误差分别为 %.4f%%、%.4f%%、%.4f%%。跨度越远离训练范围，误差越大；POD 投影误差约 0.02%%，主要偏差来自低维时间预测。当前只完成初步外插演示，较大跨度仍不准确。" % tuple(float(by[s,"tcn"]["relative_l2"])*100 for s in (9,10,12))]
lines += ["","## 演示图","","![TCN 从跨度内插到跨度外插](span_extrapolation.png)","","![外插与因果单步基线](causal_baselines.png)","","![节点 56877 的 12 毫秒预测](node56877_12ms.png)",""]
(OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
print("\n".join(lines[:29]))
