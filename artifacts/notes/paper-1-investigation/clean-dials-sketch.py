import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
W,H=16,9.6
fig,ax=plt.subplots(figsize=(W,H)); ax.set_xlim(0,W); ax.set_ylim(0,H); ax.axis("off")
M=dict(family="monospace")
def box(x,y,w,h,t,fc="#ffffff",fs=10,ec="#222222",ls="-"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.03,rounding_size=0.08",fc=fc,ec=ec,lw=2,ls=ls))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,**M)
def arr(x1,y1,x2,y2,c="#222222",ls="-"):
    ax.annotate("",(x2,y2),(x1,y1),arrowprops=dict(arrowstyle="-|>",color=c,lw=1.6,ls=ls))
ax.text(0.2,9.2,"A sketch: clean dials plus a penalised interaction head (one model, three parts)",fontsize=14,weight="bold",**M)
box(0.2,5.3,2.2,1.6,"noisy picture x\nnoise level σ\nlabels:\ndigit d, colour c")
box(3.0,5.3,2.5,1.6,"FROZEN base\n(unconditioned\ndenoiser D_0)",fc="#eeeeee")
box(6.3,7.2,3.3,1.2,"digit dial  Δ_d(x, σ, d)\nsees ONLY the digit",fc="#eaf1ff")
box(6.3,5.5,3.3,1.2,"colour dial  Δ_c(x, σ, c)\nsees ONLY the colour",fc="#eaf1ff")
box(6.3,3.6,3.3,1.3,"interaction head\nδ(x, σ, d, c)\nsees both: Paper 1's term",fc="#fff1e6",ls="--")
arr(2.4,6.1,3.0,6.1); arr(5.5,6.1,6.3,7.8); arr(5.5,6.1,6.3,6.1); arr(5.5,6.0,6.3,4.25)
box(10.4,5.3,2.6,1.6,"D = D_0\n + η_d Δ_d + η_c Δ_c\n + δ",fc="#f6f6f6")
arr(9.6,7.8,10.4,6.4); arr(9.6,6.1,10.4,6.1); arr(9.6,4.25,10.4,5.6)
box(13.6,5.3,2.2,1.6,"clean picture\nguess",fc="#ffffff")
arr(13.0,6.1,13.6,6.1)
# losses
ax.text(0.2,2.95,"Training losses",fontsize=12,weight="bold",**M)
L=[("1. fit","EDM2 denoising loss of D against the clean picture, on labelled pairs","#222222"),
   ("2. explained away","both dials fitted TOGETHER on each pair, so colour is carried by the colour dial;\nblindness alone is not enough (needs each digit seen in several colours)","#1a4fb0"),
   ("3. no leakage","a frozen attribute probe: applying Δ_c must not change the probe's DIGIT reading (penalise the dirty part)","#1a4fb0"),
   ("4. interaction kept small","λ‖δ‖²: the head is used only where the data demands it (CoInD sets it to 0; Paper 1 learns it freely)","#b05a00")]
for i,(a,b,c) in enumerate(L):
    yy=2.5-0.5*i-(0.25 if i>=2 else 0)
    ax.text(0.4,yy,a,fontsize=10.5,weight="bold",color=c,**M); ax.text(4.2,yy,b,fontsize=10,va="center" if False else "baseline",**M)
ax.text(10.4,4.7,"at sampling:\n· strengths η are the dials (Paper 2)\n· keep δ where interaction is real (Paper 1)\n· drop δ for unseen pairs (CoInD's bet)\n· add a Langevin corrector (sampler error)",fontsize=9.5,va="top",**M)
ax.text(0.2,0.1,"Illustrative design, not yet run. Reads: a leakage matrix (dial c applied, every other attribute's change), unseen-pair both-right, strength against effect.",fontsize=9,style="italic",**M)
fig.savefig("/tmp/claude-328600100/s/469534930325/scratchpad/clean-dials-sketch.png",dpi=115,bbox_inches="tight")
