import json, zipfile, uuid, os, shutil
from pathlib import Path, PurePosixPath

REQUIRED=('config.json','model.safetensors','policy_preprocessor.json','policy_postprocessor.json')

def find_checkpoint_folders(root):
    root=Path(root).resolve()
    candidates=[]
    skip={'.git','.venv','venv','node_modules','site-packages','__pycache__'}
    for current, dirs, files in os.walk(root, followlinks=False):
        folder=Path(current)
        depth=len(folder.relative_to(root).parts)
        dirs[:]=sorted(d for d in dirs if d not in skip and not (folder/d).is_symlink())
        if depth >= 8:
            dirs[:]=[]
        if folder == root and ('config.json' in files or root.name == 'pretrained_model'):
            candidates.append(folder)
        elif folder.name == 'pretrained_model':
            candidates.append(folder)
            dirs[:]=[]
    return candidates

def inspect_source(source):
    p=Path(source).expanduser().resolve()
    entries=[]
    if p.is_dir():
        from model_audit import audit_checkpoint
        for c in find_checkpoint_folders(p):
            issues=audit_checkpoint(c,files_only=True)
            name=str(c.relative_to(p)) if c != p else c.name
            entries.append({'name':name,'path':str(c.resolve()),'issues':[str(i.get('detail') or i.get('code')) for i in issues],'zip':False})
    elif p.is_file() and p.suffix.lower()=='.zip':
        with zipfile.ZipFile(p) as z:
            names=set(z.namelist())
            for config in sorted(n for n in names if n.endswith('/pretrained_model/config.json') or n=='config.json'):
                prefix=config[:-len('config.json')]
                issues=[n for n in REQUIRED if prefix+n not in names]
                try:
                    info=z.getinfo(config)
                    if info.file_size>2_000_000: raise ValueError('config quá lớn')
                    content=json.loads(z.read(config))
                    if not isinstance(content,dict) or not content.get('type'):raise ValueError('thiếu type')
                except Exception:issues.append('config.json không hợp lệ')
                for fn in ('policy_preprocessor.json','policy_postprocessor.json'):
                    if prefix+fn not in names:continue
                    try:
                        info=z.getinfo(prefix+fn)
                        if info.file_size>2_000_000:raise ValueError()
                        obj=json.loads(z.read(info))
                        if not isinstance(obj.get('steps'),list):raise ValueError()
                        for step in obj['steps']:
                            for value in list(step.get('artifacts',{}).values())+([step['state_file']] if step.get('state_file') else []):
                                if not isinstance(value,str) or '..' in PurePosixPath(value.replace('\\','/')).parts or value.startswith(('/', '\\')):issues.append(fn+' có đường dẫn không hợp lệ')
                                elif prefix+value.replace('\\','/') not in names and not any(n.startswith(prefix+value.rstrip('/')+'/') for n in names):issues.append(value)
                    except Exception:issues.append(fn+' không hợp lệ')
                entries.append({'name':prefix or 'Thư mục gốc','path':prefix,'issues':list(dict.fromkeys(issues)),'zip':True})
    else:raise ValueError('Không tìm thấy thư mục hoặc file ZIP.')
    return {'entries':entries}

def materialize(source,checkpoint,data):
    p=Path(source).expanduser().resolve()
    check=inspect_source(str(p))
    item=next((x for x in check['entries'] if x['path']==checkpoint),None)
    if not item or item['issues']:raise ValueError('Checkpoint không hợp lệ hoặc thiếu file.')
    if p.is_dir():return Path(checkpoint).resolve()
    dest=Path(data)/'models'/'local_imports'/('model-'+uuid.uuid4().hex)
    dest.mkdir(parents=True)
    try:
        with zipfile.ZipFile(p) as z:
            for info in z.infolist():
                if not info.filename.startswith(checkpoint) or info.is_dir():continue
                rel=PurePosixPath(info.filename[len(checkpoint):])
                if not rel.parts or any(x in ('..','.') for x in rel.parts) or '\\' in info.filename or rel.is_absolute() or ':' in str(rel):raise ValueError('Đường dẫn trong ZIP không hợp lệ.')
                if (info.external_attr >> 16) & 0o170000 == 0o120000:raise ValueError('ZIP chứa liên kết không được hỗ trợ.')
                out=dest.joinpath(*rel.parts)
                out.parent.mkdir(parents=True,exist_ok=True)
                with z.open(info) as source_file, out.open('xb') as target:shutil.copyfileobj(source_file,target,1024*1024)
        return dest
    except Exception:
        shutil.rmtree(dest,ignore_errors=True)
        raise
