import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fp='/usr/share/fonts/opentype/ipafont-gothic/ipagp.ttf'
fm.fontManager.addfont(fp); plt.rcParams['font.family']=fm.FontProperties(fname=fp).get_name()
d=json.load(open(sys.argv[1]))
rhos=["0.003","0.01","0.03","0.1"]
pred=[100*d["A1"]["per_rho"][r] for r in rhos]
regr=[100*d["B1"]["greedy"]["per_rho"][r] for r in rhos]
labels=["とてもゆっくり","ゆっくり","やや速い","速い"]
fig,ax=plt.subplots(figsize=(9,5.2),dpi=150)
x=range(len(rhos)); w=0.36
b1=ax.bar([i-w/2 for i in x],pred,w,color="#4a8fd9",label="混み具合の予想の外れ")
b2=ax.bar([i+w/2 for i in x],regr,w,color="#e8632b",label="道選びの遅れ")
ax.axhline(100,color="#555",lw=1.2,ls="--")
ax.text(-0.55,103,"1日16回のとき＝100",ha="left",fontsize=10,color="#555")
for bars in (b1,b2):
    for b in bars:
        h=b.get_height(); y=h-9 if 88<h<108 else h+2; c="white" if 88<h<108 else "#333"
        ax.text(b.get_x()+b.get_width()/2,y,f"{h:.0f}",ha="center",fontsize=11,color=c)
ax.set_xticks(list(x)); ax.set_xticklabels(labels,fontsize=11)
ax.set_xlabel("町の混み具合が変わる速さ",fontsize=11)
ax.set_ylabel("1日1024回考えたとき（16回＝100、低いほど良い）",fontsize=10)
ax.set_ylim(0,180)
ax.set_title("考える回数を16回から1024回に増やすと",loc="left",fontsize=13)
ax.legend(loc="upper right",fontsize=10,frameon=False)
for s in ("top","right"): ax.spines[s].set_visible(False)
fig.text(0.01,0.01,"パソコン上のシミュレーション（8×8の碁盤の目の道、96通りの町の平均。混みやすさの見込みの平均で、いちばん早そうな道を選んだ場合）",fontsize=8.5,color="#777")
fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig(sys.argv[2])
