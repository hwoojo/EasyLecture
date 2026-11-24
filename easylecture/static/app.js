const $=id=>document.getElementById(id);
const records=()=>manifest.board_pages??manifest.board_states;
const pageRestoredAvailable=()=>manifest.page_reconstruction_status==='complete'&&manifest.page_reconstructions?.length;
let currentId=null, manifest=null, currentState=0, poll=null;
const selectedBoards=new Set();
const boardNumber=(s,i)=>s.display_number??i+1;
const editOptions=(method,body)=>({method,headers:{'X-EasyLecture':'1','Content-Type':'application/json'},...(body?{body:JSON.stringify(body)}:{})});
let libraryLoading=false,libraryRefreshRequested=false,hasActiveJobs=false,lastJobsKey=null,lastTrashKey=null;
const statusLabels={queued:'대기 중',running:'처리 중',complete:'완료',failed:'실패',interrupted:'중단됨'};
function syncElapsed(label,status){
 if(Number.isFinite(status.elapsed_seconds)){
  label.dataset.elapsedBase=String(status.elapsed_seconds);label.dataset.measuredAt=String(performance.now());
  label.dataset.ticking=String(['running','queued'].includes(status.status));label.dataset.label=status.status==='queued'?'대기':'경과';
 }
}
function elapsedLabel(status){const label=text('small','','elapsed-time');syncElapsed(label,status);return label}
function confirmPurge(job){
 const dialog=$('purge-confirm');$('purge-name').textContent=job.name;
 $('purge-scope').textContent=job.purge_scope==='library_entry'?'이 강의를 목록에서 영구 삭제합니다. 외부 원본 폴더는 유지됩니다.':'이 강의의 원본 영상·판서·전사·분석 파일을 모두 삭제합니다.';
 dialog.returnValue='cancel';
 return new Promise(resolve=>{dialog.addEventListener('close',()=>resolve(dialog.returnValue==='purge'),{once:true});dialog.showModal()})
}
function updateElapsedClocks(){document.querySelectorAll('[data-elapsed-base]').forEach(e=>{
 const seconds=Number(e.dataset.elapsedBase)+(e.dataset.ticking==='true'?(performance.now()-Number(e.dataset.measuredAt))/1000:0);
 e.textContent=`${e.dataset.label} ${fmt(Math.max(0,seconds))}`;
})}
function showProcessingStatus(status){$('upload-status').replaceChildren(text('span',status.message),elapsedLabel(status));updateElapsedClocks()}
setInterval(()=>{updateElapsedClocks();if(hasActiveJobs&&!$('library').hidden)library()},1000);
const notice=message=>{$('action-status').textContent=message};
const globalFlagLabels={input_below_720p:'720p 미만 입력',transcript_failed:'음성 전사 실패',playback_conversion_failed_original_available:'재생 영상 변환 실패'};
const fmt=t=>`${Math.floor(t/3600)?Math.floor(t/3600)+':':''}${String(Math.floor(t/60)%60).padStart(2,'0')}:${String(Math.floor(t)%60).padStart(2,'0')}`;
const text=(tag,value,cls)=>{const e=document.createElement(tag);e.textContent=value;if(cls)e.className=cls;return e};
const file=p=>`/api/jobs/${currentId}/files/${p.split('/').map(encodeURIComponent).join('/')}`;
async function api(path,options){const r=await fetch(path,options);if(!r.ok){let x=await r.json().catch(()=>({detail:r.statusText}));throw new Error(typeof x.detail==='string'?x.detail:JSON.stringify(x.detail))}return r.json()}
async function library(force=false){if(libraryLoading){if(force)libraryRefreshRequested=true;return}libraryLoading=true;try{
 const jobs=await api('/api/jobs');hasActiveJobs=jobs.some(j=>['running','queued'].includes(j.status));const jobsKey=JSON.stringify(jobs.map(j=>[j.id,j.name,j.status,j.message,j.can_delete,j.analysis_mode]));if(jobsKey!==lastJobsKey){lastJobsKey=jobsKey;$('count').textContent=jobs.length;$('jobs').replaceChildren();
 if(!jobs.length)$('jobs').append(text('p','등록한 강의가 없습니다. 첫 강의를 추가해보세요.','hint'));
 for(const job of jobs){
  const row=text('div','','job'),info=text('div',''),actions=text('div','','job-actions');row.dataset.jobId=job.id;
  info.append(text('p',job.name||`강의 ${job.id.slice(0,6)}`),text('small',job.message===(statusLabels[job.status]||job.status)?job.message:`${statusLabels[job.status]||job.status} · ${job.message}`),elapsedLabel(job));row.append(info);
  if(job.status==='complete'){const b=text('button','기록 열기 →');b.onclick=()=>openJob(job.id);actions.append(b)}
  const remove=text('button','삭제','danger');remove.setAttribute('aria-label',`${job.name||'강의'} 삭제`);remove.disabled=job.can_delete===false;remove.onclick=()=>deleteLecture(job.id);actions.append(remove);row.append(actions);$('jobs').append(row);
 }
 }else{for(const job of jobs){const timer=document.querySelector(`[data-job-id="${job.id}"] .elapsed-time`);if(timer)syncElapsed(timer,job)}}
 const trash=await api('/api/trash');const trashKey=JSON.stringify(trash);if(trashKey!==lastTrashKey){lastTrashKey=trashKey;$('trash-count').textContent=`(${trash.length})`;$('trash-jobs').replaceChildren();
 for(const job of trash){
  const row=text('div','','trash-row'),restore=text('button','복원'),purge=text('button','영구 삭제','danger'),actions=text('div','','job-actions');row.append(text('span',job.name));
  restore.onclick=async()=>{try{await api(`/api/jobs/${job.id}/restore`,editOptions('POST'));notice('강의를 복원했습니다.');await library(true)}catch(e){notice(e.message)}};
  purge.onclick=async()=>{
   if(!await confirmPurge(job))return;
   purge.disabled=true;restore.disabled=true;purge.textContent='삭제 중…';
   try{await api(`/api/jobs/${job.id}/purge`,editOptions('POST',{confirmed:true}));notice('강의를 영구 삭제했습니다.');await library(true)}
   catch(e){notice(e.message);purge.disabled=false;restore.disabled=false;purge.textContent='영구 삭제'}
  };
  actions.append(restore,purge);row.append(actions);$('trash-jobs').append(row)
 }
 if(!trash.length)$('trash-jobs').append(text('p','휴지통이 비어 있습니다.','hint'));
 }updateElapsedClocks();}catch(e){lastJobsKey=null;lastTrashKey=null;$('jobs').textContent=e.message}finally{libraryLoading=false;if(libraryRefreshRequested){libraryRefreshRequested=false;library()}}}
async function deleteLecture(id){try{
 await api(`/api/jobs/${id}`,editOptions('DELETE'));
 if(currentId===id){$('video').pause();$('video').removeAttribute('src');$('video').load();$('workspace').hidden=true;$('library').hidden=false;currentId=null;manifest=null;history.replaceState(null,'',location.pathname)}
 notice('강의를 삭제했습니다. 휴지통에서 복원할 수 있습니다.');await library(true);
 }catch(e){notice(e.message)}}
$('upload').onsubmit=async e=>{e.preventDefault();const b=e.target.querySelector('button[type=submit]');b.disabled=true;showProcessingStatus({status:'running',message:'영상 업로드 중…',elapsed_seconds:0});try{const form=new FormData(e.target);if(!form.get('subtitles').size)form.delete('subtitles');const job=await api('/api/jobs',{method:'POST',headers:{'X-EasyLecture':'1'},body:form});showProcessingStatus({status:'queued',message:'처리 대기',elapsed_seconds:0});poll=setInterval(async()=>{try{const s=await api(`/api/jobs/${job.id}`);showProcessingStatus(s);await library(true);if(s.status==='complete'||s.status==='failed'){clearInterval(poll);b.disabled=false;if(s.status==='complete')await openJob(job.id)}}catch(err){clearInterval(poll);b.disabled=false;$('upload-status').textContent=err.message}},1800)}catch(err){$('upload-status').textContent=err.message;b.disabled=false}};
async function openJob(id){try{currentId=id;manifest=await api(`/api/jobs/${id}/manifest`);$('library').hidden=true;$('workspace').hidden=false;$('title').textContent=manifest.source.name;$('global-flags').textContent=(manifest.quality_flags||[]).filter(x=>globalFlagLabels[x]).map(x=>globalFlagLabels[x]).join(' · ');$('global-flags').hidden=!$('global-flags').textContent;$('video').src=file(manifest.playback);$('video-error').textContent='';$('state-count').textContent=records().length;$('mode').value=pageRestoredAvailable()?'restored':'source';$('mode').querySelector('[value=restored]').disabled=!!manifest.board_pages&&!pageRestoredAvailable();$('search').value='';selectedBoards.clear();renderDeletedBoards();renderStates();selectState(0);history.replaceState(null,'',`#${id}`)}catch(e){$('upload-status').textContent=e.message}}
function updateBoardSelection(){
 $('selected-count').textContent=selectedBoards.size?`${selectedBoards.size}개 선택`:'';
 $('delete-selected-boards').disabled=selectedBoards.size===0;
 $('select-all-boards').disabled=records().length===0;
}
function renderStates(){const q=$('search').value.toLocaleLowerCase();$('states').replaceChildren();records().forEach((s,i)=>{
 const segs=manifest.transcript.segments.filter(t=>s.transcript_ids.includes(t.id));if(q&&!segs.some(t=>t.text.toLocaleLowerCase().includes(q)))return;
 const number=boardNumber(s,i),row=text('div','','state-item'),check=document.createElement('input');check.type='checkbox';check.checked=selectedBoards.has(s.id);check.setAttribute('aria-label',`판서 ${number} 선택`);check.onchange=()=>{if(check.checked)selectedBoards.add(s.id);else selectedBoards.delete(s.id);updateBoardSelection()};
 const b=text('button','',`state-button${i===currentState?' active':''}`),f=manifest.source_frames.find(f=>f.id===s.selected_frame_id),im=document.createElement('img');
 const rb=manifest.page_reconstructions?.find(r=>r.board_page_id===s.id);im.src=file($('mode').value==='restored'&&rb?rb.image:f.image);im.loading='lazy';im.alt=`판서 ${number}`;
 b.append(im,text('small',`${fmt(s.start)} — ${fmt(s.end)}`),text('span',`판서 ${number}`));b.onclick=()=>selectState(i);row.append(check,b);$('states').append(row)
 });updateBoardSelection()}
function renderDeletedBoards(){
 const deleted=manifest.deleted_boards||[];$('deleted-board-count').textContent=`(${deleted.length})`;$('deleted-boards').replaceChildren();
 for(const s of deleted){const row=text('div','','trash-row'),b=text('button','복원');row.append(text('span',`판서 ${s.display_number} · ${fmt(s.start)}`));b.onclick=()=>editBoards([s.id],false);row.append(b);$('deleted-boards').append(row)}
 if(!deleted.length)$('deleted-boards').append(text('p','삭제한 판서가 없습니다.','hint'));
}
async function editBoards(ids,deleting=true){
 if(!ids.length)return;
 const oldId=records()[currentState]?.id,oldIndex=currentState,job=currentId;
 try{await api(`/api/jobs/${job}/boards/${deleting?'delete':'restore'}`,editOptions('POST',{ids}));
  const updated=await api(`/api/jobs/${job}/manifest`);if(currentId!==job)return;manifest=updated;selectedBoards.clear();$('state-count').textContent=records().length;renderDeletedBoards();
  let next=records().findIndex(s=>s.id===oldId);if(next<0)next=Math.max(0,Math.min(oldIndex,records().length-1));selectState(next);
  notice(`${ids.length}개 판서를 ${deleting?'삭제':'복원'}했습니다.`);
 }catch(e){notice(e.message)}
}
function selectState(index){
 currentState=index;const s=records()[index];$('board-empty').hidden=!!s;$('board-content').hidden=!s;if(!s){$('ocr-regions').replaceChildren();renderStates();renderTranscript();return;}
 const r=manifest.board_pages?manifest.page_reconstructions?.find(r=>r.board_page_id===s.id):manifest.reconstructed_boards.find(r=>r.board_state_id===s.id);
 const f=manifest.source_frames.find(f=>f.id===s.selected_frame_id);
 const restored=$('mode').value==='restored'&&!!r;
 $('board-title').textContent=`판서 ${boardNumber(s,index)}`;
 $('period').textContent=`${fmt(s.start)} — ${fmt(s.end)}`;
 const p=restored?r.image:f.image;$('board-image').src=file(p);$('image-link').href=file(p);
 renderStates();renderTranscript();renderOCR()
}
function renderTranscript(){const s=records()[currentState],all=$('all-transcript').checked;const tr=manifest.transcript;$('transcript-hint').textContent=all?'전체 강의의 전사문입니다.':'선택한 판서 구간의 전사문입니다.';let statusMsg='';if(tr.status==='failed')statusMsg='음성 전사에 실패했습니다.';else if(tr.status==='skipped')statusMsg='음성 전사를 실행하지 않았습니다.';$('transcript-status').textContent=statusMsg;$('transcript-status').hidden=!statusMsg;$('transcript').replaceChildren();const segments=tr.segments.filter(t=>all||s?.transcript_ids.includes(t.id));if(!segments.length)$('transcript').append(text('p','표시할 전사문이 없습니다.','hint'));segments.forEach(t=>{const b=text('button','','cue');b.dataset.start=t.start;b.dataset.end=t.end;b.append(text('time',`${fmt(t.start)} — ${fmt(t.end)}`),document.createTextNode(t.text));b.onclick=()=>seek(t.start);$('transcript').append(b)})}
function seek(t){$('video').currentTime=t;$('video').play().catch(()=>{})}
$('video').ontimeupdate=()=>{const t=$('video').currentTime;document.querySelectorAll('.cue').forEach(e=>e.classList.toggle('playing',t>=Number(e.dataset.start)&&t<Number(e.dataset.end)))};
$('video').onerror=()=>{$('video-error').textContent='이 브라우저에서 재생할 수 없는 영상 형식입니다.'};
$('mode').onchange=()=>selectState(currentState);$('search').oninput=renderStates;$('all-transcript').onchange=renderTranscript;$('back').onclick=()=>{$('workspace').hidden=true;$('library').hidden=false;$('video').pause();history.replaceState(null,'',location.pathname);library()};
library();if(/^[a-f0-9]{24}$/.test(location.hash.slice(1)))openJob(location.hash.slice(1));

function renderOCR(){
 const page=records()[currentState],ocr=manifest.ocr;
 const result=ocr?.pages?.find(p=>p.board_page_id===page.id);
 $('ocr-regions').replaceChildren();$('ocr-actions').hidden=true;$('ocr-message').textContent='';$('ocr-message').hidden=true;
 if(!result){$('ocr-status').textContent=ocr?.status==='failed'?'처리 실패':'미실행';$('ocr-message').textContent=ocr?.status==='failed'?'판서 텍스트 인식에 실패했습니다.':'이 기록에는 판서 텍스트가 없습니다.';$('ocr-message').hidden=false;return}
 $('ocr-status').textContent=ocr.language==='ko'?'한글·영문':'영문';
 $('ocr-actions').hidden=!result.regions.length;
 $('ocr-copy').onclick=async()=>{try{await navigator.clipboard.writeText(result.text);$('ocr-message').textContent='텍스트를 복사했습니다.';$('ocr-message').hidden=false}catch(e){$('ocr-message').textContent='클립보드 복사에 실패했습니다. 아래 텍스트를 직접 선택해 복사하세요.';$('ocr-message').hidden=false}};
 if(!result.regions.length)$('ocr-regions').append(text('p','인식된 글자가 없습니다.','hint'));
 for(const region of result.regions){
  const row=text('div','','ocr-region');const a=document.createElement('a');a.href=file(region.image);a.target='_blank';a.rel='noopener';
  const im=document.createElement('img');im.src=file(region.image);im.loading='lazy';im.alt=`인식 영역 ${region.order}`;a.append(im);
  row.append(a,text('p',region.text));$('ocr-regions').append(row);
 }
}

$('delete-lecture').onclick=()=>deleteLecture(currentId);
$('delete-current-board').onclick=()=>{const s=records()[currentState];if(s)editBoards([s.id])};
$('delete-selected-boards').onclick=()=>editBoards([...selectedBoards]);
$('select-all-boards').onclick=()=>{const all=selectedBoards.size===records().length;selectedBoards.clear();if(!all)records().forEach(s=>selectedBoards.add(s.id));renderStates()};
