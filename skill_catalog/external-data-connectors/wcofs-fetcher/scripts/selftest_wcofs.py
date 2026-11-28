"""Offline scientific, source-identity and resume regression tests."""
import datetime as dt,io,json,tempfile,unittest
from pathlib import Path
import numpy as np
from netCDF4 import Dataset
import wcofs_fetcher as w

def fixture(path,hour=0,vt=2,shift=0):
    with Dataset(path,'w') as n:
        for key,size in [('ocean_time',1),('eta_rho',3),('xi_rho',4),('s_rho',2),('s_w',3)]:n.createDimension(key,size)
        def var(key,dims,values,units=None):
            v=n.createVariable(key,'f8',dims,fill_value=-9999);v[:]=values
            if units:v.units=units
            return v
        var('ocean_time',('ocean_time',),[hour*3600],'seconds since 2025-05-02 00:00:00')
        x,y=np.meshgrid([-121.2,-121.,-120.8,-120.6],[34.8,35.,35.2])
        for key,a in [('lon_rho',x+shift),('lat_rho',y),('mask_rho',np.ones_like(x)),('h',np.ones_like(x)*20)]:var(key,('eta_rho','xi_rho'),a)
        for key,a in [('s_rho',[-.75,-.25]),('Cs_r',[-.75,-.25]),('s_w',[-1,-.5,0]),('Cs_w',[-1,-.5,0])]:var(key,('s_w',) if len(a)==3 else ('s_rho',),a)
        var('hc',(),5);var('Vtransform',(),vt)
        var('zeta',('ocean_time','eta_rho','xi_rho'),np.ones((1,3,4))*.3,'meter')
        var('temp',('ocean_time','s_rho','eta_rho','xi_rho'),np.broadcast_to(np.array([8.,12.])[None,:,None,None],(1,2,3,4)),'Celsius').long_name='potential temperature'
        var('salt',('ocean_time','s_rho','eta_rho','xi_rho'),np.broadcast_to(np.array([34.,33.])[None,:,None,None],(1,2,3,4)))

def request():return dict(schema='wcofs_request_v1',start='2025-05-02T00:00:00Z',end='2025-05-02T03:00:00Z',bbox=[-121.1,34.9,-120.7,35.1],variables=['temp','salt','zeta'])
def item(hour=0):
    cycle=dt.datetime(2025,5,2,3,tzinfo=w.UTC);lead=21+hour
    key=f'wcofs/netcdf/2025/05/02/wcofs.t03z.20250502.fields.n{lead:03}.nc'
    return dict(key=key,url=w.ENDPOINT+'/'+key,bytes=1,etag='"fixture"',last_modified='2026-01-01T00:00:00Z',**w.parse_key(key))

class Response(io.BytesIO):
    def __init__(self,data,headers,status=200):super().__init__(data);self.headers=headers;self.status=status
class Tests(unittest.TestCase):
    def test_time_and_selection(self):
        r=w.validate_request(request());a=item();self.assertEqual(a['valid_time'],r['start'])
        self.assertTrue(w.select(r,[a])['complete']);self.assertFalse(w.select(r,[])['complete'])
        altered=dict(a,etag='"different"')
        with self.assertRaises(ValueError):w.select(r,[a,altered])
        for key,value in [('start','2025-05-02T01:00:00Z'),('variables',['u']),('bbox',[-120,35,-121,34])]:
            with self.assertRaises(ValueError):w.validate_request(dict(r,**{key:value}))
        self.assertIsNone(w.parse_key(a['key'].replace('n021','f021')))
        self.assertIsNone(w.parse_key(a['key'].replace('/05/02/','/05/03/')))
    def test_vertical_transforms(self):
        h=np.array([[10.,20.]]);eta=np.array([[[.3,.5]]])
        for vt in [1,2]:
            z=w.physical_depths(h,eta,np.array([-1,-.5,0]),np.array([-1,-.5,0]),5,vt)
            np.testing.assert_allclose(z[0,0],-h);np.testing.assert_allclose(z[0,-1],eta[0]);self.assertTrue(np.all(np.diff(z,axis=1)>0))
        with self.assertRaises(ValueError):w.physical_depths(h,eta,[-1,0],[-1,0],5,3)
    def test_download_resume_identity_and_clock(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);src=root/'source.nc';fixture(src);raw=src.read_bytes();a=dict(item(),bytes=len(raw));target=root/'raw/file.nc';target.parent.mkdir()
            partial=target.with_suffix('.nc.part');partial.write_bytes(raw[:100]);w.save(partial.with_suffix('.identity.json'),a)
            def opener(req,timeout):
                if req.headers['Range']=='bytes=0-99':return Response(raw[:100],{'ETag':a['etag'],'Content-Range':f'bytes 0-99/{len(raw)}'},206)
                self.assertEqual(req.headers['Range'],'bytes=100-');self.assertEqual(req.headers['If-match'],a['etag'])
                return Response(raw[100:],{'ETag':a['etag'],'Content-Range':f'bytes 100-{len(raw)-1}/{len(raw)}'},206)
            record=w.download(a,target,opener);self.assertEqual(record['sha256'],w.sha(src));self.assertEqual(w.download(a,target,opener),record)
            target.write_bytes(b'broken')
            with self.assertRaises(ValueError):w.download(a,target,opener)
            wrong=dict(a,valid_time='2025-05-02T03:00:00Z');other=root/'other.nc'
            with self.assertRaises(ValueError):w.download(wrong,other,lambda req,timeout:Response(raw,{'ETag':a['etag']}))
    def test_corrupt_partial_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);src=root/'source.nc';fixture(src);raw=src.read_bytes();a=dict(item(),bytes=len(raw));target=root/'dest.nc';partial=target.with_suffix('.nc.part')
            partial.write_bytes(b'corrupted!');w.save(partial.with_suffix('.identity.json'),a)
            with self.assertRaises(ValueError):w.download(a,target,lambda req,timeout:Response(raw[:10],{'ETag':a['etag'],'Content-Range':f'bytes 0-9/{len(raw)}'},206))
    def test_extract_health_and_raw_values(self):
        with tempfile.TemporaryDirectory() as folder:
            r=Path(folder);(r/'raw').mkdir();a=item();raw=r/'raw'/Path(a['key']).name;fixture(raw)
            a['bytes']=raw.stat().st_size;info=w.inspect_file(raw)
            w.save(raw.with_suffix('.commit.json'),dict(source=a,sha256=w.sha(raw),bytes=a['bytes'],inspection=info))
            req=w.validate_request(request());w.save(r/'request.json',req);w.save(r/'plan.json',dict(request=req,objects=[a],complete=True))
            m=w.extract(r);self.assertTrue(m['complete']);self.assertTrue(w.health(r)['passed'])
            self.assertEqual(w.extract(r),m)
            with Dataset(raw) as source,Dataset(r/'subset.nc') as subset:
                np.testing.assert_array_equal(source['temp'][:],subset['temp'][:]);np.testing.assert_array_equal(source['salt'][:],subset['salt'][:]);self.assertEqual(subset['temp'].long_name,'potential temperature')
                np.testing.assert_allclose(subset['z_w'][0,0],-subset['h'][:]);np.testing.assert_allclose(subset['z_w'][0,-1],subset['zeta'][0])
            raw.write_bytes(b'corrupt');self.assertFalse(w.health(r)['passed'])
    def test_listing_failure_is_not_missing_coverage(self):
        def fail(*args,**kwargs):raise OSError('endpoint unavailable')
        with self.assertRaises(OSError):w.list_day(w.utc('2025-05-02T00:00:00Z'),fail)
    def test_geometry_drift_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            r=Path(folder);(r/'raw').mkdir();items=[]
            for hour in [0,3]:
                a=item(hour);raw=r/'raw'/Path(a['key']).name;fixture(raw,hour=hour,shift=.01 if hour else 0)
                a['bytes']=raw.stat().st_size;w.save(raw.with_suffix('.commit.json'),dict(source=a,sha256=w.sha(raw),inspection=w.inspect_file(raw)));items.append(a)
            req=w.validate_request(dict(request(),end='2025-05-02T06:00:00Z'));w.save(r/'request.json',req);w.save(r/'plan.json',dict(request=req,objects=items,complete=True))
            with self.assertRaisesRegex(ValueError,'geometry/schema drift'):w.extract(r)
            self.assertFalse((r/'extraction.json').exists());self.assertFalse((r/'subset.nc').exists())
if __name__=='__main__':unittest.main(verbosity=2)
