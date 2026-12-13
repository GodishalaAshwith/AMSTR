"""Small CPU probe for a completed, trusted Run 1 folder. No training or test data."""
import copy, json, sqlite3, sys
from pathlib import Path

out = Path(sys.argv[1]).resolve()
def read(name):
    return json.loads((out/name).read_text(encoding="utf-8"))

settings, protocol = read("run_settings.json"), read("protocol.json")
repo = (Path(sys.argv[2]) if len(sys.argv)>2 else
        out.parent/"source"/("AMSTR-"+settings["code_revision"]))
assert (repo/"openrec").is_dir(), f"Missing cached source at {repo}"
sys.path[:0] = [str(out), str(repo)]
import run1_pipeline as p
import torch, yaml
from torchvision import transforms as T
from torch.utils.data import default_collate
from tools.data.ratio_dataset_tvresize import RatioDataSetTVResize
from openrec.preprocess import create_operators
from openrec.modeling import build_model
from openrec.postprocess import build_post_process

torch.set_num_threads(4)
p.seed_all(settings["seed"])
assert p.sha(out/"vocabulary.txt")==protocol["vocab"]
cfg = yaml.safe_load((out/"resolved_config.yml").read_text(encoding="utf-8"))
def relocate(x):
    if isinstance(x,dict):
        for k,v in x.items():
            if k=="character_dict_path": x[k]=str(out/"vocabulary.txt")
            else: relocate(v)
    elif isinstance(x,list):
        for v in x: relocate(v)
relocate(cfg)
post = build_post_process(copy.deepcopy(cfg["PostProcess"]),cfg["Global"])
model = build_model(copy.deepcopy(cfg["Architecture"])).eval()
# Bypass Samples.__init__, which would rebuild the database.
s = p.Samples.__new__(p.Samples)
s.db = sqlite3.connect((out/"samples.sqlite").as_uri()+"?mode=ro",uri=True)
s.images = p.Images(settings["data_root"])
s.eval_ops = create_operators(copy.deepcopy(cfg["Eval"]["dataset"]["transforms"]),cfg["Global"])
r = s.resize = RatioDataSetTVResize.__new__(RatioDataSetTVResize)
r.padding_rand = r.padding_doub = False
r.error = 0
r.base_shape = [[64,64],[96,48],[112,40],[128,32]]
r.base_h = 32
r.interpolation = T.InterpolationMode.BICUBIC
r.transforms = T.Compose([T.ToTensor(),T.Normalize(.5,.5)])
batches=[]
for split in ("train","validation"):
    for ratio in (2,4,6):
        ids=[]
        for domain in ("Latin","Indic"):
            ids.extend(i for i, in s.db.execute(
                "SELECT i FROM samples WHERE split=? AND domain=? AND ratio=? ORDER BY i LIMIT 8",
                (split,domain,ratio)))
        if ids:
            items=[s.item(i,False) for i in ids]
            batches.append((split,ratio,default_collate([v for v,_ in items]),[row for _,row in items]))
s.db.close()
s.images.close()
assert {b[0] for b in batches}=={"train","validation"}
report={"checks":[],"examples":[]}
def mean(x):
    return round(float(x.float().mean()),6) if torch.isfinite(x).all() else None

@torch.inference_mode()
def check(step,mode,split,ratio,batch,rows):
    features=[]
    hook=model.encoder.register_forward_hook(lambda m,i,y: features.append(y.flatten(1)))
    try: pred=model(batch[0],data=batch[1:])
    finally: hook.remove()
    c,g=pred["ctc_pred"],pred["gtc_pred"]
    if isinstance(g,list): g=g[-1]
    (gp,gl),(cp,cl)=post(pred,[t.numpy() for t in batch])
    ci,gi=c.argmax(-1),g[:,0].argmax(-1)
    info=dict(step=step,mode=mode,split=split,ratio=ratio,n=len(rows),
        image_std=mean(batch[0].flatten(1).std(1)),
        feature_variation=mean(features[0].std(0,unbiased=False)),
        finite=all(bool(torch.isfinite(x).all()) for x in [features[0],c,g]),
        blank_fraction=mean(ci==0),blank_probability=mean(c[:,:,0]),
        eos_first_fraction=mean(gi==0),eos_first_probability=mean(g[:,0,0]),
        ctc_empty=sum(not x[0] for x in cp),gtc_empty=sum(not x[0] for x in gp),
        reference_mismatches=sum(a[0]!=b[0] or a[0]!=row["transcription"] for a,b,row in zip(cl,gl,rows)))
    report["checks"].append(info)
    for i in sorted({0,len(rows)-1}):
        report["examples"].append(dict(step=step,mode=mode,split=split,id=rows[i]["sample_id"],
            reference=rows[i]["transcription"],ctc_label=cl[i][0],gtc_label=gl[i][0],
            ctc_ids=ci[i].tolist(),gtc_first=int(gi[i]),ctc=cp[i][0],gtc=gp[i][0]))

for name in ["best","latest"]:
    ck=torch.load(out/(name+".pth"),map_location="cpu",weights_only=False)
    assert ck["fingerprint"]==protocol["fingerprint"]
    model.load_state_dict(ck["state_dict"],strict=True)
    step=ck["step"]
    del ck
    report[name]=dict(step=step,nonfinite=[k for k,v in model.state_dict().items() if not torch.isfinite(v).all()])
    model.eval()
    for mode in ["eval","batch_stats"]:
        if mode=="batch_stats":
            for layer in model.modules():
                if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm):
                    layer.train()
                    layer.track_running_stats=False
        for b in batches: check(step,mode,*b)
        for split in ["train","validation"]:
            group=[v for v in report["checks"] if (v["step"],v["mode"],v["split"])==(step,mode,split)]
            print(name,step,mode,split,{k:sum(v[k] for v in group) for k in ["n","ctc_empty","gtc_empty","reference_mismatches"]},
                  "finite",all(v["finite"] for v in group))
    for layer in model.modules():
        if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm): layer.track_running_stats=True
path=out.parent/(out.name+"_diagnostic.json")
p.write_json(path,report)
print("Report saved to",path)
