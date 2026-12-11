"""Reconstruct all Table 4 facilities and costs from numeric inputs and phantoms."""
from pathlib import Path
import argparse,json
import numpy as np

MODULE=Path(__file__).resolve().parent
REPO=MODULE.parents[2]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=REPO/'results/reference/uniform_initialization')
    args=p.parse_args()
    largest=0.0; count=0
    for seed in range(3):
        x=np.load(MODULE/f'inputs/seed{seed}.npz',allow_pickle=False)['test']
        params=json.loads((MODULE/f'reference_parameters/seed{seed}.json').read_text())
        groups=params['groups'];selection=params['selection']
        order=['no_phantom','symmetric','role_diagonal','role_horizontal']
        assert selection['method']==min(order,key=lambda n:(selection['validation_scores'][n],order.index(n)))
        assert selection['test_used'] is False
        models={'no_phantom':None,'old_frozen_replay':params['single_start']['phantoms'],**{k:v['phantoms'] for k,v in params['branches'].items()}}
        models['validation_selected']=models[selection['method']]
        for name,phi in models.items():
            outputs=[]
            for k,group in enumerate(groups):
                values=x[:,group,:]
                if phi is not None:
                    pp=np.asarray(phi[k],dtype=x.dtype)
                    values=np.concatenate((values,np.broadcast_to(pp,(len(x),*pp.shape))),axis=1)
                outputs.append(np.sort(values,axis=1)[:,(values.shape[1]-1)//2])
            y=np.stack(outputs,axis=1)
            cost=np.sqrt(np.sum((x[:,:,None,:]-y[:,None,:,:])**2,axis=-1)).min(-1).sum(-1)
            z=np.load(args.results/f'seed{seed}/{name}_evaluation.npz',allow_pickle=False)
            assert np.array_equal(y,z['facilities']),(seed,name,'placement')
            error=float(np.max(np.abs(cost-z['costs'])))
            assert error<2e-6,(seed,name,error)
            largest=max(largest,error);count+=1
    print(json.dumps({'reconstructed_method_seed_runs':count,'maximum_absolute_cost_error':largest,'validation_choices_verified':True},indent=2))

if __name__=='__main__':main()
