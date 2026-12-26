"""Paired confidence intervals comparing new and retained cooperation."""
from html import escape

CASES = [
    ("046", "N10-P10", "5000", "同一学习率", "Matched learning rate"),
    ("049", "Keep65-N10", "5000", "独立验证", "Independent test"),
    ("050", "Keep65-N10", "15000", "15,000 回合", "15,000 episodes"),
    ("051", "Keep65-N10", "5000", "20% 噪声", "20% noise"),
    ("052", "Keep65-N10", "5000", "4 个暗号", "Four signals"),
    ("061", "N10-Keep65", "5000", "4 个暗号复核，反向比较", "Four signals, reversed"),
    ("059", "Ease16-N10", "5000", "加速后与旧方法比较", "Accelerated vs original"),
    ("056", "Split800-Keep65", "5000", "共同约定试探", "Shared probe schedule"),
    ("057", "Split800-Keep65", "5000", "约定试探，20% 噪声", "Probes with 20% noise"),
]


def chart(blocks, english=False):
    ink,muted,green,rust="#172f31","#456366","#00695c","#a54e26"
    def t(zh,en):
        return en if english else zh
    title=t("新搭档表现与旧搭档较差侧能同时改善吗？","New and old partners after a swap")
    desc=t("每行先给出比较的两种方法，再显示配对差及 95% 区间。数值以百分点为单位。",
           "Each row compares two methods. Dots show pair averages and bars show 95% intervals in percentage points.")
    out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 850" width="1280" height="850" role="img" aria-labelledby="title desc">',
         '<title id="title">'+escape(title)+'</title><desc id="desc">'+escape(desc)+'</desc>',
         '<rect width="1280" height="850" rx="20" fill="#fafaf5"/>',
         '<g font-family="Segoe UI, Microsoft YaHei UI, Noto Sans CJK SC, sans-serif" font-variant-numeric="tabular-nums">']
    def text(x,y,label,size=16,weight=400,color=ink,anchor="start"):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(label)}</text>')
    def line(x1,y1,x2,y2,color="#d2dfd9",width=1,dash=False):
        attr=' stroke-dasharray="5 5"' if dash else ''
        out.append(f'<path d="M{x1:.2f} {y1}L{x2:.2f} {y2}" stroke="{color}" stroke-width="{width}"{attr}/>')
    text(34,37,"SIGNALLAB     /     0.8     ·     "+t("独立样本","INDEPENDENT SAMPLES"),14,700,green)
    text(32,82,title,32,700)
    text(34,116,t("左列方法减右列方法，点为配对均值差，线为 95% 区间，单位为百分点。虚线表示预设下限门槛。",
                  "First method minus second. Dots show paired differences, bars show 95% intervals in pp. Dashed lines mark the required lower limits."),17,400,muted)
    text(34,166,t("研究和参照","Study and reference"),17,700)
    text(327,166,t("样本对","Pairs"),16,650,ink,"middle")
    axes=[("N",394,692,-1.5,1.5,[-1,-.5,0,.5,1],-1,
           t("新搭档 N","New partner N")),("W",832,1160,-4,12,[-4,0,2,4,8,12],2,
           t("两侧回配取低值 W","Weaker old role W"))]
    for i in (1,3,5,7):
        out.append(f'<rect x="23" y="{204+i*60}" width="1234" height="60" rx="5" fill="#e9f2eb"/>')
    for metric,start,end,lo,hi,ticks,threshold,label in axes:
        def pos(v):
            return start+(v-lo)*(end-start)/(hi-lo)
        text(start,166,label,17,700)
        for tick in ticks:
            gate=tick==threshold
            line(pos(tick),202,pos(tick),744,rust if gate else "#889e99" if tick==0 else "#cedbd6",
                 1.6 if gate else 1,gate)
            text(pos(tick),195,f"{tick:g}",13,600,rust if gate else muted,"middle")
        for i,(block,key,ep,zh,en) in enumerate(CASES):
            row=blocks[block]["result"]
            test=row["comparisons"][ep][key]
            if test["thresholds"][metric]*100!=threshold:
                raise ValueError("Incompatible interval threshold")
            val=test["paired"][metric]
            a,b,c=[100*val[k] for k in ("lo","mean","hi")]
            if not lo<=a<=b<=c<=hi:
                raise ValueError("Interval would be clipped")
            y=234+i*60
            color=green if a>threshold else rust
            if metric=="N":
                text(34,y-3,block+"    "+key.replace("-"," − "),16,650)
                text(34,y+17,t(zh,en),14,400,muted)
                text(327,y+5,str(row["n"]),16,600,ink,"middle")
            out.append(f'<g><title>{metric} {b:+.3f} [{a:+.3f}, {c:+.3f}]</title>')
            line(pos(a),y,pos(c),y,color,3.5)
            for x in (pos(a),pos(c)):
                line(x,y-6,x,y+6,color,2)
            out.append(f'<circle cx="{pos(b):.3f}" cy="{y}" r="6" fill="{color}" stroke="#fafaf5" stroke-width="1.5"/></g>')
            number=f"{b:+.2f}" if abs(b)>=.005 else "≈ 0"
            text(end+77,y+6,number,17,700,color,"end")
    line(32,753,1240,753)
    text(34,784,t("常规判据要求 N 的区间下限高于 −1，W 的区间下限高于 +2。棕色表示未达到相应判据。",
                   "A lower limit must exceed −1 pp for N and +2 pp for W. Brown marks a missed threshold."),16,600)
    text(34,816,t("每对先平均两个方向。除 050 外均取 5,000 回合。不同样本不合并，低分风险与实际磨合成本见明细。",
                   "Average AB and BA per pair. All rows use 5,000 episodes except 050. Samples stay separate. See the report for risk and training costs."),15,400,muted)
    return "\n".join(out+["</g></svg>"])+"\n"
