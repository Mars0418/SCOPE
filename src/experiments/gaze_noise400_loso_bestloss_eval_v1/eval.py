"""Evaluate best_loss.pt of gaze_noise400_loso_v1 runs; frozen code reused via source patch, output to evaluation_bestloss/."""
import os,sys,json,inspect,textwrap
fold=sys.argv[1];seed=int(sys.argv[2]);os.environ['MVGT_LOSO_FOLD']=fold
from experiments.gaze_noise400_loso_v1 import worker
r=worker.bind()
src=textwrap.dedent(inspect.getsource(r.evaluate))
subs=[("out=d/'evaluation'","out=d/'evaluation_bestloss'"),
      ("d/'best_3d.pt'","d/'best_loss.pt'"),
      ("expected=min(history,key=lambda h:h['val']['distance_3d_cm'])","expected=min(history,key=lambda h:h['val']['loss'])"),
      ("selected_checkpoint='best_3d.pt',checkpoint_metric=selection.METRIC","selected_checkpoint='best_loss.pt',checkpoint_metric='validation_total_loss'"),
      ("'MIX400_3D_EVALUATED'","'LN400_BESTLOSS_EVALUATED'")]
for a,b in subs:
    assert src.count(a)==1,a; src=src.replace(a,b)
src=src.replace('def evaluate(','def evaluate_bestloss(')
exec(compile(src,'evaluate_bestloss','exec'),r.__dict__)
r.evaluate_bestloss(fold,'C0400',seed)
