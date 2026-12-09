"""Full SFT with TRL, explicit labels and TensorBoard."""
from pathlib import Path
import json, os
from .common import parser, load_config, prepared_manifest, gpu_check, write_json, versions, digest
from .model import load_base, sync, cast_training_weights

def main():
    import torch
    from datasets import load_from_disk
    from transformers import AutoTokenizer, TrainerCallback, set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from trl import SFTConfig, SFTTrainer
    from torch.utils.tensorboard import SummaryWriter
    from .collator import MaskedCollator
    p=parser(__doc__); p.add_argument('--steps',type=int); p.add_argument('--output'); p.add_argument('--resume',action='store_true'); a=p.parse_args()
    c=load_config(a.config); prep,m=prepared_manifest(c); gpu_check(); set_seed(c['seed'])
    t=c['training']; steps=t['max_steps'] if a.steps is None else a.steps
    out=Path(a.output or c['output_dir']); out.mkdir(parents=True,exist_ok=True)
    run={'prepared_manifest':m,'training':t,'max_steps':steps,'weight_dtype':c['weight_dtype'],'versions':versions()}
    from .common import read_json
    if a.resume:
        if not (out/'run_config.json').exists() or read_json(out/'run_config.json')!=run: raise ValueError('Resume requires exactly the same prepared data, config, schedule and package versions')
        resume=get_last_checkpoint(str(out))
        if not resume: raise ValueError('No trainer checkpoint to resume')
    else:
        if any(out.iterdir()): raise ValueError('Output not empty: choose a fresh --output')
        resume=None
    write_json(out/'run_config.json',run)
    tok=AutoTokenizer.from_pretrained(prep/'tokenizer',trust_remote_code=True)
    data=load_from_disk(str(prep/'dataset'))
    model=load_base(c,prep,m,tok)
    cast_training_weights(model,c['weight_dtype'])
    collator=MaskedCollator(tok.pad_token_id)
    sample=data['train'][0]; assert collator([sample])['labels'][0].tolist()==sample['labels']
    assert all(p.requires_grad for p in model.parameters())
    print('Trainable parameters:',sum(p.numel() for p in model.parameters()),'dtype:',next(model.parameters()).dtype)
    class MemoryLogger(TrainerCallback):
        def on_train_begin(self,args,state,control,**kw):
            torch.cuda.reset_peak_memory_stats(); self.writer=SummaryWriter(str(out/'tensorboard-memory'))
        def on_log(self,args,state,control,logs=None,**kw):
            item=dict(logs or {},step=state.global_step,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
            with (out/'metrics.jsonl').open('a') as f: f.write(json.dumps(item,default=str)+'\n')
            for key in ('peak_allocated_gib','peak_reserved_gib'): self.writer.add_scalar('gpu/'+key,item[key],state.global_step)
            self.writer.flush()
        def on_train_end(self,args,state,control,**kw): self.writer.close()
    os.environ["TENSORBOARD_LOGGING_DIR"]=str(out/"tensorboard")
    args=SFTConfig(output_dir=str(out),run_name=out.name,
        max_length=c['max_length'],packing=False,padding_free=False,dataset_kwargs={'skip_prepare_dataset':True},
        assistant_only_loss=False,completion_only_loss=False,loss_type='nll',
        per_device_train_batch_size=t['micro_batch'],per_device_eval_batch_size=1,
        gradient_accumulation_steps=t['grad_accum'],learning_rate=t['learning_rate'],optim=t['optim'],
        weight_decay=0.01,max_grad_norm=1.0,lr_scheduler_type='cosine',warmup_steps=0.03,
        bf16=True,fp16=False,tf32=True,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},
        use_cache=False,use_liger_kernel=False,num_train_epochs=t['epochs'],max_steps=steps,
        logging_steps=t['logging_steps'],logging_first_step=True,logging_nan_inf_filter=False,
        eval_strategy='steps',eval_steps=t['eval_steps'],prediction_loss_only=True,
        save_strategy='steps',save_steps=t['save_steps'],save_total_limit=t['save_total_limit'],save_only_model=False,
        report_to=['tensorboard'],seed=c['seed'],data_seed=c['seed'],remove_unused_columns=False,dataloader_num_workers=0)
    trainer=SFTTrainer(model=model,args=args,train_dataset=data['train'],eval_dataset=data['validation'],processing_class=tok,data_collator=collator,callbacks=[MemoryLogger()])
    batch=next(iter(trainer.get_train_dataloader()))
    assert (batch['labels'][batch['attention_mask']==0]==-100).all()
    assert (batch['labels']==tok.eos_token_id).any(), 'EOS missing from labels'
    try:
        result=trainer.train(resume_from_checkpoint=resume)
        write_json(out/'train_metrics.json',result.metrics)
        write_json(out/'eval_metrics.json',trainer.evaluate())
    except torch.cuda.OutOfMemoryError:
        print('CUDA OOM. Exit process; lower max_length and reprepare, or change optimizer/weight_dtype. Do not reuse partial run as a controlled baseline.')
        raise
    sync(trainer.model,tok)
    trainer.save_model(str(out/'final')); tok.save_pretrained(out/'final')
    write_json(out/'final/sft_provenance.json',{'prepared_manifest':m,'run':run,'step':trainer.state.global_step})
    write_json(out/'log_history.json',trainer.state.log_history)
    print('Final:',out/'final')
if __name__=='__main__': main()
