#!/usr/bin/env python3
"""Create an instrumented copy of the released SSF code (ssf.py, utils.py). Training is unchanged: the copy only
records predictions of the SAME models before and after each window's update, and restores the RNG state so the
extra predictions cannot influence training.   python3 make_instrumented.py <SSF folder>"""
import sys, os
d=sys.argv[1]; s=open(os.path.join(d,"ssf.py")).read(); u=open(os.path.join(d,"utils.py")).read()
def R(t,a,b,n=1):
    assert t.count(a)==n,(t.count(a),a); return t.replace(a,b)
u=R(u,"device='cuda'","device=('cuda' if torch.cuda.is_available() else 'cpu')",2)      # allow CPU
s=R(s,"from utils import *","from utils_i import *\nimport os, time")
s=R(s,"args = parser.parse_args()",'''parser.add_argument("--seed_start", type=int, default=5011)
parser.add_argument("--seed_count", type=int, default=5)
parser.add_argument("--train_scaler", action="store_true", help="fit the scaler on the training file only")
parser.add_argument("--no_shuffle", action="store_true", help="keep the test file order")
parser.add_argument("--out", default="ssf_runs")
args = parser.parse_args(); os.makedirs(args.out, exist_ok=True)''')
s=R(s,"seed = 5011\nseed_round = 5","seed = args.seed_start\nseed_round = args.seed_count")
s=R(s,"    # Convert to torch tensors\n",'''    if args.train_scaler:
        _dr = ['labels5', 'labels2'] if dataset == 'nsl' else ['label']
        _a, _b = (KDDTrain, KDDTest) if dataset == 'nsl' else (UNSWTrain, UNSWTest)
        x_test = MinMaxScaler().fit(_a.drop(_dr, axis=1)).transform(_b.drop(_dr, axis=1))
    # Convert to torch tensors
''')
s=R(s,"    permutation = torch.randperm(x_test.size(0))\n","    permutation = torch.randperm(x_test.size(0))\n    if args.no_shuffle: permutation = torch.arange(x_test.size(0))\n")
s=R(s,"####################### start online training #######################",'''    _t0 = time.time(); _rng = torch.get_rng_state()
    _frozen = y_pred_before_online if dataset == 'nsl' else evaluate_inputs(model, x_test_left_epoch, device)
    torch.set_rng_state(_rng); _pre, _post, _true_lab, _drift = [], [], [], []
####################### start online training #######################''')
s=R(s,"        # Optimize masks for old and new data\n",'''        # RECORD: predict the window BEFORE any update on it (same model that enters this window)
        _rng = torch.get_rng_state()
        _pre.append(np.asarray(evaluate(normal_recon_temp, x_train_this_epoch, y_train_this_epoch, x_test_this_epoch, 0, model)) if dataset == 'nsl'
                    else evaluate_inputs(model, x_test_this_epoch, device))
        torch.set_rng_state(_rng); _drift.append(bool(drift))
        # Optimize masks for old and new data
''')
s=R(s,"        # Re-training model\n",'''        # RECORD: window positions of the records whose TRUE labels were used
        _w = torch.where(M_t >= 0.5)[0].cpu().numpy(); _r = labeled_indices_current.cpu().numpy()
        _pos = np.r_[_w, _r[len(_w):]] if len(_w) < num_labeled_sample else _w[_r]
        assert torch.equal(x_train_this_epoch[new_mask == 1], x_test_this_epoch[torch.as_tensor(_pos, device=device)])
        _true_lab.append(start_idx - sample_interval + _pos)
        # Re-training model
''')
s=R(s,"        y_train_detection = torch.cat(","        _post.append(np.asarray(predict_label))\n        y_train_detection = torch.cat(")
s=s.rstrip()+'''
    np.savez_compressed(os.path.join(args.out, "%s_scaler%d_order%d_s%d.npz" % (dataset, args.train_scaler, args.no_shuffle, current_seed)),
        y=y_test_left_epoch.cpu().numpy(), pre=np.concatenate(_pre), post=np.concatenate(_post), frozen=np.asarray(_frozen),
        test_size=test_size, window=sample_interval, released_mask=mask, true_labelled=np.concatenate(_true_lab), drift=np.array(_drift), sec=time.time()-_t0)
    print("RECORDED seed", current_seed, "%.0fs" % (time.time()-_t0), flush=True)
'''
open(os.path.join(d,"ssf_i.py"),"w").write(s); open(os.path.join(d,"utils_i.py"),"w").write(u); print("written ssf_i.py, utils_i.py")
