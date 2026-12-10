import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
rows=[("Sampler error","the product is right,\nthe sampler can't reach it","Langevin / HMC correctors,\nsequential Monte Carlo","Du et al. 2023, SuperDiff","no","—"),
("Marginal bias\n(dirty scores)","an expert's score carries\nanother concept implicitly","decompose or clean\nthe scores","COMET, Liu et al. 2023,\nCoInD","no (needs labels\naround each concept)","Paper 2: clean dials"),
("Interaction","the joint holds something\nno single concept carries","learn the missing term\nfrom joint examples","CFGComposer,\nLoRA correction","yes","Paper 1"),
("Stacking with\nstrengths","dials trained apart\ninterfere when stacked","a correction between\ndials","Concept Sliders","a few","Paper 4"),
("In the wild","does any of it hold\non real data","the same remedies,\nreal benchmarks","—","depends","Paper 3")]
cols=["Error","What goes wrong","Remedy","Others' work","Joint examples?","Ours"]
W=[2.1,3.0,2.7,2.6,2.4,2.4]; X=[0]; [X.append(X[-1]+w) for w in W]
fig,ax=plt.subplots(figsize=(16,8.3)); ax.set_xlim(0,X[-1]); ax.set_ylim(-0.6,len(rows)+1.4); ax.axis("off")
M=dict(family="monospace")
ax.text(0,len(rows)+1.1,"Why composing diffusion models fails: one row per error, one remedy each",fontsize=14,weight="bold",**M)
for j,c in enumerate(cols): ax.text(X[j]+0.1,len(rows)+0.35,c,fontsize=11,weight="bold",**M)
fills=["#f2f2f2","#eaf1ff","#fff1e6","#eef7ee","#f7eef7"]
for i,r in enumerate(rows):
    y=len(rows)-1-i
    ax.add_patch(FancyBboxPatch((0.02,y+0.05),X[-1]-0.04,0.9,boxstyle="round,pad=0.01,rounding_size=0.05",fc=fills[i],ec="#222",lw=1.3))
    for j,t in enumerate(r): ax.text(X[j]+0.1,y+0.5,t,va="center",fontsize=10,weight="bold" if j in (0,5) else "normal",**M)
ax.text(0,-0.5,"Cat x dog hybrid touches three rows: marginal bias\n ('a cat' = one cat filling the frame), interaction (two bodies, layout), and the overlap Bradley's theory forbids.",fontsize=9.5,style="italic",**M)
fig.savefig(__file__.replace(".py",".png"),dpi=110,bbox_inches="tight")
