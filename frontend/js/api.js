/* API helper. Override with window.API_BASE when frontend and API are hosted separately. */
const API_BASE=window.API_BASE||'';
async function api(path,options={}){const res=await fetch(API_BASE+path,options);if(!res.ok){let detail;try{detail=(await res.json()).detail}catch{}throw Error(detail||`${res.status} ${res.statusText}`)}const type=res.headers.get('content-type')||'';return type.includes('application/json')?res.json():res}
async function uploadDataset(file){const fd=new FormData();fd.append('file',file);return api('/api/dataset/upload',{method:'POST',body:fd})}
