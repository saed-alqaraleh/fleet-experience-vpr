EXPECTED_PCA='558f7f58a781b7c9fe2cb699fcc0936809a10f7db9d737f57c830a7ed177e64f'
PCA_NAMES={'hog_pca.npz','boreas_hog_pca.npz'}
def recover_pca():
 checked=[]
 def verify(raw,source):
  h=sha_bytes(raw);checked.append((str(source),h));print('PCA candidate:',source,h,flush=True)
  return raw if h==EXPECTED_PCA else None
 # Exact location recovered from original November 26 conversation.
 candidates=[ROOT/'boreas_hog_pca.npz',ROOT/'hog_pca.npz',ROOT/'results_georeferenced'/'boreas_hog_pca.npz',Path('/content/boreas_hog_pca.npz'),Path('/content/hog_pca.npz')]
 seen=set()
 for p in candidates:
  if p.is_file():
   seen.add(str(p));raw=verify(p.read_bytes(),p)
   if raw is not None:return raw,str(p)
 # Original ZIP filenames and plausible alternate historical packages.
 archives=[ROOT/'Boreas_final.zip',ROOT/'Boreas_final_2.zip',ROOT/'Boreas_provisional.zip']
 for p in archives:
  if not p.is_file():continue
  seen.add(str(p))
  with zipfile.ZipFile(p) as z:
   for n in z.namelist():
    if Path(n).name.lower() in PCA_NAMES:
     raw=verify(z.read(n),str(p)+'::'+n)
     if raw is not None:return raw,str(p)+'::'+n
 # Search standalone PCA names and likely archives across the mounted MyDrive.
 for root,dirs,files in os.walk('/content/drive/MyDrive'):
  dirs[:]=[d for d in dirs if d not in {'.git','__pycache__','checkpoints','records','groups','pairs','camera','raw_cache','images_and_contact_sheets'}]
  for name in files:
   p=Path(root)/name;low=name.lower()
   if str(p) in seen:continue
   if low in PCA_NAMES or ('boreas' in low and 'pca' in low and low.endswith('.npz')):
    raw=verify(p.read_bytes(),p)
    if raw is not None:return raw,str(p)
   elif low.endswith('.zip') and ('boreas' in low or 'p1_3' in low) and 'result' not in low and 'descriptor' not in low and 'delivery' not in low:
    try:
     with zipfile.ZipFile(p) as z:
      for n in z.namelist():
       if Path(n).name.lower() in PCA_NAMES:
        raw=verify(z.read(n),str(p)+'::'+n)
        if raw is not None:return raw,str(p)+'::'+n
    except (zipfile.BadZipFile,OSError) as e:print('Skipped unreadable archive',p,str(e))
 save_json('PCA_search_failed.json',{'expected':EXPECTED_PCA,'checked':checked})
 raise FileNotFoundError('Exact original crop-corrected PCA not found. Recover boreas_hog_pca.npz (or hog_pca.npz) with SHA256 '+EXPECTED_PCA+'; no PCA fitting or substitution allowed.')
pca,pca_source=recover_pca()
with np.load(io.BytesIO(pca),allow_pickle=False) as z:
 assert 'mean' in z and 'components' in z,list(z.files)
 assert z['mean'].shape==(18972,) and z['components'].shape==(1024,18972)
 print('PCA verified:',pca_source,z['mean'].shape,z['components'].shape,flush=True)
save_json('PCA_provenance.json',{'source':pca_source,'sha256':EXPECTED_PCA})
