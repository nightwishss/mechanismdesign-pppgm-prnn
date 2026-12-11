"""Verify source hashes, saved arrays, and the published rounding of Tables 1–12."""
from pathlib import Path
import argparse,hashlib,json,re
from export_numeric_results import ROOT,MAIN,LEARNING,PHANTOM,CONTEXT,build_tables,read_json,write_json

def rounded(v,n):return float(f'{v:.{n}f}')
def pairs(row,fields,decimals):
 return [rounded(row[k+s],decimals if isinstance(decimals,int) else decimals[k]) for k in fields for s in ['', '_seed_sd']]
def table_matrices(t):
 out={};lookup=lambda rows,**filters:next(r for r in rows if all(r[k]==v for k,v in filters.items()))
 out[1]=[]
 for K in [1,2,3]:
  for n in [5,8,10,15]:
   row=[K,n]
   for m in MAIN:
    r=lookup(t[1],K=K,n=n,method=m);row+=pairs(r,['social_cost'],3)
    if m=='prnn':row+=[rounded(r['mean_profile_max_gain'],4)]
   out[1].append(row)
 out[2]=[[r['K'],r['n'],rounded(r['lowest_mean_social_cost'],3),rounded(r['prnn_reduction_vs_pp_pgm_percent'],2)] for r in t[2]]
 fields=['social_cost','mean_gain','mean_profile_max_gain']
 out[3]=[pairs(lookup(t[3],method=m),fields,4) for m in PHANTOM]
 out[4]=[pairs(lookup(t[4],method=m),['social_cost'],4)+[rounded(lookup(t[4],method=m)['improvement_pct_vs_no_phantom'],2)] for m in ['no_phantom','old_frozen_replay','symmetric','role_diagonal','role_horizontal']]
 out[5]=[sum([pairs(lookup(t[5],scenario=scenario,method=m),['social_cost'],4) for scenario in ['stable_context','latent_translation']],[]) for m in CONTEXT]
 out[6]=[[K]+pairs(lookup(t[6],K=K,method=m),fields,4) for K in [2,3] for m in LEARNING]
 out[7]=[]
 for r in t[7]:out[7].append([r['steps'],r['batch_size'],r['train_profiles'],r['validation_profiles'],r['test_profiles']]+[int(x) for x in re.findall(r'\d+',r['checked_agents_n_to_m'])]+[r['lr_mech'],r['adv_lr']])
 for no in [8,9,10]:
  out[no]=[[n]+pairs(lookup(t[no],n=n,method=m),fields,{'social_cost':3,'mean_gain':4,'mean_profile_max_gain':4}) for n in [5,8,10,15] for m in MAIN]
 out[11]=[[r['seed']]+[rounded(r[k],5) for k in ['weak_mean_gain','strong_mean_gain','weak_mean_profile_max','strong_mean_profile_max']] for r in t[11]]
 out[12]=[[d,n,K]+[rounded(lookup(t[12],d=d,n=n,K=K,method=m)[k],5) for k in ['mean_cost','mean_gain','mean_profile_max_gain']] for d,n,K in [(2,50,5),(3,100,10)] for m in MAIN]
 return {str(k):v for k,v in out.items()}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,default=ROOT/'results/reference');p.add_argument('--report',type=Path,default=ROOT/'results/tables/verification.json');args=p.parse_args()
 manifest=read_json(ROOT/'results/source_manifest.json');assert not manifest.get('unavailable_files'), 'Some recorded source files were unavailable during packaging'
 for item in manifest['files']:
  path=ROOT/item['path'];actual=hashlib.sha256(path.read_bytes()).hexdigest()
  assert actual==item['sha256'],f'Changed archive file: {item["path"]}'
 tables,rows=build_tables(args.reference)
 expected=read_json(ROOT/'results/published_numeric_values.json')['tables'];actual=table_matrices(tables)
 assert actual==expected,'Published numerical cells differ after rounding'
 report={'raw_array_checks_passed':True,'source_file_hashes_checked':len(manifest['files']),'main_method_seed_results':len(rows['main']),'uniform_method_seed_results':len(rows['uniform']),'context_method_scenario_seed_results':len(rows['context']),'search_audit_seeds':len(rows['audits']),'published_numeric_tables_matched':12,'retrained_models':False,'scope':'Numeric aggregation from saved arrays; context costs also recomputed geometrically. Checkpoints are not required for this operation.','standard_deviation':'Sample SD across training seeds; blank for one-seed scale results.'}
 write_json(args.report,report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
