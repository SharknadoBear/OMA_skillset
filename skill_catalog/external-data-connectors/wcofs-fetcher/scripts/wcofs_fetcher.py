#!/usr/bin/env python3
"""Historical WCOFS native scalar acquisition with exact-time and hash QA."""
from __future__ import annotations
import argparse,datetime as dt,hashlib,json,os,re,shutil,time,urllib.error,urllib.parse,urllib.request,xml.etree.ElementTree as ET
from pathlib import Path
UTC=dt.timezone.utc
ENDPOINT='https://noaa-nos-ofs-pds.s3.amazonaws.com'
NS={'s':'http://s3.amazonaws.com/doc/2006-03-01/'}
STEP=dt.timedelta(hours=3)
def iso(t):return t.astimezone(UTC).isoformat().replace('+00:00','Z')
def utc(s):
    t=dt.datetime.fromisoformat(s.replace('Z','+00:00'))
    if t.tzinfo is None:raise ValueError('Explicit UTC offset required')
    return t.astimezone(UTC)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(p)
def validate_request(r):
    r=dict(r)
    if set(r)-{'schema','start','end','bbox','variables'}:raise ValueError('Unknown request keys')
    if r.get('schema')!='wcofs_request_v1':raise ValueError('Expected wcofs_request_v1')
    a,b=utc(r['start']),utc(r['end'])
    if not a<b or (b-a).days>370:raise ValueError('Require a positive bounded interval <=370 days')
    if any(t.minute or t.second or t.microsecond or t.hour%3 for t in [a,b]):raise ValueError('Endpoints must lie on three-hour UTC grid')
    box=list(map(float,r['bbox']))
    if len(box)!=4 or not(-180<=box[0]<box[2]<=180 and -90<=box[1]<box[3]<=90):raise ValueError('Invalid bbox')
    variables=r.get('variables',['temp','salt','zeta'])
    if not variables or len(set(variables))!=len(variables) or set(variables)-{'temp','salt','zeta'}:raise ValueError('Supported native scalars: temp,salt,zeta')
    return dict(schema='wcofs_request_v1',start=iso(a),end=iso(b),bbox=box,variables=variables)
def expected(r):
    a,b=utc(r['start']),utc(r['end']);return [a+i*STEP for i in range(int((b-a)/STEP))]
def parse_key(key):
    m=re.fullmatch(r'wcofs/netcdf/(\d{4})/(\d{2})/(\d{2})/wcofs\.t03z\.(\d{8})\.fields\.n(\d{3})\.nc',key)
    if not m:return None
    y,mo,d,date,n=m.groups();n=int(n)
    if date!=y+mo+d or n not in range(3,25,3):return None
    cycle=dt.datetime.strptime(date,'%Y%m%d').replace(hour=3,tzinfo=UTC)
    return dict(cycle=iso(cycle),valid_time=iso(cycle-dt.timedelta(hours=24)+dt.timedelta(hours=n)),nowcast_index=n)
def list_day(day,opener=urllib.request.urlopen):
    prefix=day.strftime('wcofs/netcdf/%Y/%m/%d/');token=None;items=[]
    while True:
        params={'list-type':2,'prefix':prefix,'max-keys':1000}
        if token:params['continuation-token']=token
        with opener(ENDPOINT+'/?'+urllib.parse.urlencode(params),timeout=40) as response:root=ET.fromstring(response.read())
        for x in root.findall('s:Contents',NS):
            key=x.findtext('s:Key',namespaces=NS);parsed=parse_key(key)
            if parsed:
                size=int(x.findtext('s:Size',namespaces=NS));etag=x.findtext('s:ETag',namespaces=NS);modified=x.findtext('s:LastModified',namespaces=NS)
                if size<=0 or not etag or not modified:raise ValueError('Incomplete object metadata')
                items.append(dict(key=key,url=ENDPOINT+'/'+urllib.parse.quote(key,safe='/'),bytes=size,etag=etag,last_modified=modified,**parsed))
        if root.findtext('s:IsTruncated',namespaces=NS)!='true':break
        token=root.findtext('s:NextContinuationToken',namespaces=NS)
        if not token:raise ValueError('Truncated listing without continuation token')
    return items
def select(r,items):
    lookup={};duplicates=[]
    for item in items:
        if item['valid_time'] in lookup:
            other=lookup[item['valid_time']]
            if item!=other:raise ValueError('Conflicting source record: '+item['valid_time'])
            duplicates.append(item['key'])
        lookup[item['valid_time']]=item
    want=[iso(t) for t in expected(r)];missing=[t for t in want if t not in lookup]
    return dict(objects=[lookup[t] for t in want if t in lookup],missing_times=missing,duplicate_keys=duplicates,complete=not missing)
def inventory(request,run_dir,opener=urllib.request.urlopen):
    r=validate_request(request);run=Path(run_dir);run.mkdir(parents=True,exist_ok=True)
    if (run/'request.json').exists() and read(run/'request.json')!=r:raise ValueError('Run directory belongs to different request')
    save(run/'request.json',r);a,b=utc(r['start']),utc(r['end']);day=a.replace(hour=0);items=[]
    while day<=b+dt.timedelta(days=1):items.extend(list_day(day,opener));day+=dt.timedelta(days=1)
    out=dict(request=r,**select(r,items));save(run/'inventory.json',out);return out
def plan(run_dir):
    run=Path(run_dir);inv=read(run/'inventory.json')
    if not inv['complete']:raise ValueError('Missing required WCOFS times: '+str(inv['missing_times'][:8]))
    out=dict(inv,full_object_bytes=sum(i['bytes'] for i in inv['objects']),object_count=len(inv['objects']),estimated_network_bytes='Full objects; bbox/variable selection only reduces extracted output',free_bytes=shutil.disk_usage(run).free)
    save(run/'plan.json',out);return out
def inspect_file(path):
    import numpy as np
    from netCDF4 import Dataset,num2date
    with Dataset(path) as n:
        for k in ['ocean_time','temp','salt','zeta','h','lon_rho','lat_rho','mask_rho','s_rho','s_w','Cs_r','Cs_w','hc','Vtransform']:
            if k not in n.variables:raise ValueError('Missing native coordinate/field: '+k)
        t=n['ocean_time'];values=np.asarray(t[:]);dates=num2date(values,t.units,calendar=getattr(t,'calendar','standard'),only_use_cftime_datetimes=False)
        times=[iso(dt.datetime(x.year,x.month,x.day,x.hour,x.minute,x.second,tzinfo=UTC)) for x in dates]
        return dict(times=times,dimensions={k:len(v) for k,v in n.dimensions.items()},variables={k:dict(dimensions=list(v.dimensions),shape=list(v.shape),dtype=str(v.dtype),units=getattr(v,'units',None),long_name=getattr(v,'long_name',None)) for k,v in n.variables.items()},Vtransform=int(np.asarray(n['Vtransform'][:]).item()))
def download(item,destination,opener=urllib.request.urlopen):
    dest=Path(destination);dest.parent.mkdir(parents=True,exist_ok=True);receipt=dest.with_suffix('.commit.json')
    if receipt.exists():
        record=read(receipt)
        if record['source']!=item or not dest.exists() or dest.stat().st_size!=item['bytes'] or sha(dest)!=record['sha256']:raise ValueError('Corrupt or changed committed WCOFS object')
        return record
    if dest.exists():raise ValueError('Uncommitted final destination; reconcile before reuse')
    partial=dest.with_suffix('.nc.part');side=partial.with_suffix('.identity.json')
    if side.exists() and read(side)!=item:raise ValueError('Partial file has different source identity')
    if partial.exists() and not side.exists():raise ValueError('Unidentified partial file')
    save(side,item)
    offset=partial.stat().st_size if partial.exists() else 0
    if offset:
        if offset>item['bytes']:raise ValueError('Partial file exceeds expected size')
        req=urllib.request.Request(item['url'],headers={'If-Match':item['etag'],'Range':f'bytes=0-{offset-1}'})
        remote_hash=hashlib.sha256();received=0
        with opener(req,timeout=120) as response:
            if response.status!=206 or response.headers.get('ETag')!=item['etag'] or not response.headers.get('Content-Range','').startswith('bytes 0-'):raise ValueError('Partial-prefix verification was not honored')
            for block in iter(lambda:response.read(4*1024*1024),b''):remote_hash.update(block);received+=len(block)
        if received!=offset or remote_hash.hexdigest()!=sha(partial):raise ValueError('Partial file differs from source prefix')
    last=None
    for attempt in range(3):
        offset=partial.stat().st_size if partial.exists() else 0
        if offset>item['bytes']:raise ValueError('Partial file exceeds expected size')
        if offset==item['bytes']:break
        headers={'If-Match':item['etag']}
        if offset:headers['Range']=f'bytes={offset}-'
        try:
            with opener(urllib.request.Request(item['url'],headers=headers),timeout=120) as response:
                if response.headers.get('ETag')!=item['etag']:raise ValueError('Source ETag changed')
                if offset and (response.status!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {offset}-')):raise ValueError('Range resume was not honored')
                if not offset and response.status!=200:raise ValueError('Expected full object response')
                with partial.open('ab' if offset else 'wb') as f:
                    for block in iter(lambda:response.read(4*1024*1024),b''):f.write(block)
            if partial.stat().st_size!=item['bytes']:raise OSError('Short download')
            break
        except (OSError,TimeoutError,urllib.error.URLError) as e:
            last=e
            if isinstance(e,urllib.error.HTTPError) and e.code not in [408,429,500,502,503,504]:raise
            if attempt==2:raise
            time.sleep(2**attempt)
    if partial.stat().st_size!=item['bytes']:raise OSError(str(last))
    info=inspect_file(partial)
    if len(info['times'])!=1 or abs((utc(info['times'][0])-utc(item['valid_time'])).total_seconds())>1:raise ValueError('Decoded source time disagrees with planned valid time')
    record=dict(source=item,sha256=sha(partial),bytes=partial.stat().st_size,inspection=info)
    partial.replace(dest);save(receipt,record);side.unlink();return record
def fetch(run_dir,max_files=None):
    run=Path(run_dir);p=read(run/'plan.json');r=validate_request(p['request'])
    if not p['complete'] or r!=read(run/'request.json'):raise ValueError('Incomplete or conflicting plan')
    uncommitted=[i for i in p['objects'] if not (run/'raw'/Path(i['key']).name).with_suffix('.commit.json').exists()]
    if shutil.disk_usage(run).free<=2*sum(i['bytes'] for i in uncommitted):raise ValueError('Insufficient disk: require twice uncommitted full-object bytes')
    lock=run/'writer.lock'
    with lock.open('x') as f:json.dump(dict(pid=os.getpid(),host=__import__('socket').gethostname()),f)
    records=[];new=0
    try:
        for i in p['objects']:
            target=run/'raw'/Path(i['key']).name;committed=target.with_suffix('.commit.json').exists()
            if not committed and max_files is not None and new>=max_files:break
            records.append(download(i,target));new+=not committed
            print(json.dumps(dict(fetched=len(records),planned=len(p['objects']),new=new,valid_time=i['valid_time'])),flush=True)
        result=dict(complete=len(records)==len(p['objects']),records=records);save(run/'fetch_manifest.json',result);return result
    finally:lock.unlink()
def physical_depths(h,zeta,s,cs,hc,vtransform):
    import numpy as np
    h=np.asarray(h);eta=np.asarray(zeta);s=np.asarray(s)[:,None,None];cs=np.asarray(cs)[:,None,None]
    if np.any(h<=0):raise ValueError('Nonpositive source bathymetry')
    if vtransform==1:
        z0=hc*(s-cs)+cs*h
        z=z0[None]+eta[:,None]*(1+z0[None]/h)
    elif vtransform==2:
        z0=(hc*s+cs*h)/(hc+h)
        z=eta[:,None]+(eta[:,None]+h)*z0
    else:raise ValueError('Unsupported ROMS Vtransform')
    return z
def extract(run_dir):
    import numpy as np
    from netCDF4 import Dataset,num2date,date2num
    run=Path(run_dir);p=read(run/'plan.json');out=run/'subset.nc';commit=run/'extraction.json'
    if commit.exists():
        m=read(commit)
        if not out.exists() or sha(out)!=m['sha256']:raise ValueError('Corrupt committed extraction')
        if m['plan_sha256']!=sha(run/'plan.json'):raise ValueError('Extraction plan changed')
        return m
    if out.exists():raise ValueError('Uncommitted subset exists')
    records=[]
    for item in p['objects']:
        raw=run/'raw'/Path(item['key']).name;m=read(raw.with_suffix('.commit.json'))
        if m['source']!=item or sha(raw)!=m['sha256']:raise ValueError('Invalid native input')
        records.append((raw,m))
    a=records[0][0]
    with Dataset(a) as n:
        lon=np.asarray(n['lon_rho'][:]);lat=np.asarray(n['lat_rho'][:]);mask=np.asarray(n['mask_rho'][:],bool);west,south,east,north=p['request']['bbox']
        good=(lon>=west)&(lon<=east)&(lat>=south)&(lat<=north)&mask
        if not good.any():raise ValueError('No source-wet bbox support')
        iy,ix=np.where(good);ys=slice(max(0,iy.min()-1),min(len(lon),iy.max()+2));xs=slice(max(0,ix.min()-1),min(lon.shape[1],ix.max()+2))
        geometry=['lon_rho','lat_rho','mask_rho','h','s_rho','s_w','Cs_r','Cs_w','hc','Vtransform']
        geometry += [k for k in ['Vstretching','angle'] if k in n.variables]
        ref={k:np.ma.asarray(n[k][:]).copy() for k in geometry}
        time_units=n['ocean_time'].units;calendar=getattr(n['ocean_time'],'calendar','standard')
    tmp=out.with_suffix('.partial.nc');valid_counts=[];ranges={k:[float('inf'),-float('inf')] for k in p['request']['variables']}
    with Dataset(a) as first,Dataset(tmp,'w',format='NETCDF4') as result:
        result.setncatts({k:first.getncattr(k) for k in first.ncattrs()});result.setncattr('wcofs_extraction','Native curvilinear scalar subset; source clocks and conventions retained; WCOFS assimilates HF radar')
        result.setncattr('source_plan_sha256',sha(run/'plan.json'))
        dims={'ocean_time':len(records),'eta_rho':ys.stop-ys.start,'xi_rho':xs.stop-xs.start,'s_rho':len(ref['s_rho']),'s_w':len(ref['s_w'])}
        for k,size in dims.items():result.createDimension(k,size)
        for k in geometry+['ocean_time']+p['request']['variables']:
            v=first[k];fill=getattr(v,'_FillValue',None);kwargs={'fill_value':fill} if fill is not None else {}
            if v.ndim:kwargs.update(zlib=True,complevel=3)
            w=result.createVariable(k,v.dtype,v.dimensions,**kwargs);w.setncatts({key:v.getncattr(key) for key in v.ncattrs() if key!='_FillValue'})
            if k in geometry:w[:]=v[ys,xs] if v.ndim==2 else v[:]
        for k,vertical in [('z_rho','s_rho'),('z_w','s_w')]:
            w=result.createVariable(k,'f8',('ocean_time',vertical,'eta_rho','xi_rho'),zlib=True,complevel=3,fill_value=-9999.);w.units='m';w.positive='up';w.long_name='Physical vertical coordinate relative to source vertical datum'
        wet=ref['mask_rho'][ys,xs].astype(bool);h=np.asarray(ref['h'][ys,xs]);hc=float(ref['hc']);vt=int(ref['Vtransform'])
        if np.any(h[wet]<=0):raise ValueError('Nonpositive source-wet bathymetry')
        for j,(raw,record) in enumerate(records):
            with Dataset(raw) as n:
                for k in geometry:
                    if not np.ma.allequal(n[k][:],ref[k]):raise ValueError('Source geometry/schema drift: '+k)
                if n['ocean_time'].units!=time_units or getattr(n['ocean_time'],'calendar','standard')!=calendar:raise ValueError('Source time-unit drift')
                info=inspect_file(raw)
                if info['times']!=record['inspection']['times']:raise ValueError('Source clock changed')
                result['ocean_time'][j]=n['ocean_time'][0]
                eta=np.ma.asarray(n['zeta'][:,ys,xs]);
                for k in p['request']['variables']:
                    v=n[k]
                    if v.dimensions!=first[k].dimensions or v.shape[0]!=1:raise ValueError('Source field dimension drift')
                    values=np.ma.asarray(v[:,ys,xs] if v.ndim==3 else v[:,:,ys,xs]);mask3=np.broadcast_to(wet,values.shape)
                    finite=np.isfinite(np.ma.filled(values,np.nan))&~np.ma.getmaskarray(values)
                    if not np.all(finite[mask3]):raise ValueError('Missing value at source-wet point: '+k)
                    if k=='salt' and np.any(values[mask3]<0):raise ValueError('Negative source-wet salinity')
                    ranges[k][0]=min(ranges[k][0],float(values[mask3].min()));ranges[k][1]=max(ranges[k][1],float(values[mask3].max()))
                    result[k][j]=np.ma.masked_where(~mask3,values)[0]
                for k,s,cs in [('z_rho','s_rho','Cs_r'),('z_w','s_w','Cs_w')]:
                    z=physical_depths(np.where(wet,h,1),np.where(wet,np.ma.filled(eta,np.nan),0),ref[s],ref[cs],hc,vt)
                    if not np.all(np.isfinite(z[...,wet])) or np.any(np.diff(z,axis=1)[...,wet]<=0):raise ValueError('Invalid physical vertical coordinates')
                    if k=='z_w':
                        np.testing.assert_allclose(z[:,0][:,wet],np.broadcast_to(-h,z[:,0].shape)[:,wet],atol=1e-8,rtol=0)
                        np.testing.assert_allclose(z[:,-1][:,wet],np.asarray(eta)[:,wet],atol=1e-8,rtol=0)
                    result[k][j]=np.ma.masked_where(~np.broadcast_to(wet,z.shape),z)[0]
                valid_counts.append(int(wet.sum()))
            if (j+1)%24==0:result.sync()
    tmp.replace(out)
    m=dict(complete=True,sha256=sha(out),plan_sha256=sha(run/'plan.json'),records=len(records),bbox=p['request']['bbox'],source_variables_preserved=True,native_grid_preserved=True,native_vertical_transform=vt,source_wet_cells=valid_counts,scalar_ranges=ranges,source_hashes={raw.name:record['sha256'] for raw,record in records})
    save(commit,m);return m
def health(run_dir):
    run=Path(run_dir);p=read(run/'plan.json');checks=[]
    for item in p['objects']:
        path=run/'raw'/Path(item['key']).name;receipt=path.with_suffix('.commit.json')
        good=path.exists() and receipt.exists()
        if good:
            r=read(receipt);good=r['source']==item and path.stat().st_size==item['bytes'] and sha(path)==r['sha256'] and inspect_file(path)['times']==[item['valid_time']]
        checks.append(dict(key=item['key'],passed=good))
    complete=all(x['passed'] for x in checks) and len(checks)>0
    extraction=read(run/'extraction.json') if (run/'extraction.json').exists() else None
    ok=complete and extraction is not None and (run/'subset.nc').exists() and sha(run/'subset.nc')==extraction['sha256'] and extraction['plan_sha256']==sha(run/'plan.json')
    result=dict(passed=ok,raw_complete=complete,extraction_complete=extraction is not None,objects=checks);save(run/'health_check.json',result);return result
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['inventory','plan','fetch','inspect','extract','health']);parser.add_argument('--request',type=Path);parser.add_argument('--run-dir',type=Path);parser.add_argument('--file',type=Path);parser.add_argument('--max-files',type=int)
    a=parser.parse_args()
    if a.command=='inspect':out=inspect_file(a.file)
    elif a.command=='inventory':out=inventory(read(a.request),a.run_dir)
    elif a.command=='plan':out=plan(a.run_dir)
    elif a.command=='fetch':out=fetch(a.run_dir,a.max_files)
    elif a.command=='extract':out=extract(a.run_dir)
    else:out=health(a.run_dir)
    print(json.dumps(out,indent=2,allow_nan=False))
    return 1 if a.command=='health' and not out['passed'] else 0
if __name__=='__main__':raise SystemExit(main())
