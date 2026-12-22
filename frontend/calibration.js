export const distSizes = [4,5,8,12,14];
export const example = `K = [[1200, 0, 960],
     [0, 1200, 540],
     [0, 0, 1]]
dist = [-0.12, 0.03, 0, 0, -0.001]`;

export function formatCalibration({K,dist}) {
  const parts=[];
  if (K.flat().every(Number.isFinite)) parts.push('K = ['+K.map(row=>'['+row.join(', ')+']').join(',\n     ')+']');
  if (dist.every(Number.isFinite)) parts.push('dist = ['+dist.join(', ')+']');
  return parts.join('\n');
}

// Accept JSON lists and NumPy's whitespace-separated arrays. Never execute pasted code.
function arrays(text) {
  const normalized=text.trim().replace(/^(?:np\.)?array\(([\s\S]+)\)$/, '$1')
    .replace(/(\d|\.)\s+(?=[-+.\d])/g,'$1,').replace(/\]\s+\[/g,'],[')
    .replace(/(^|[\s,\[])([+-]?)\.(?=\d)/g,'$1$20.').replace(/(\d)\.(?=[,\s\]eE])/g,'$1')
    .replace(/(^|[\s,\[])\+(?=\d)/g,'$1').replace(/,\s*\]/g,']');
  try { return JSON.parse('['+normalized+']'); }
  catch { throw new Error('请检查数组括号和数字，按示例粘贴 K 和 dist。'); }
}

export function parseCalibration(input) {
  const text=input.trim().replace(/，/g,',').replace(/：/g,':');
  let K,dist;
  if (text.startsWith('{')) {
    const [obj,...rest]=arrays(text);
    if (rest.length || Object.keys(obj).some(k=>!['K','dist'].includes(k))) throw new Error('对象只支持 K 和 dist 两个字段。');
    ({K,dist}=obj);
  } else if (/^(K|dist)\s*[:=]/i.test(text)) {
    const parts=text.split(/\b(K|dist)\s*[:=]/i);
    const values={};
    for(let i=1;i<parts.length;i+=2){
      const key=parts[i].toLowerCase();
      if(key in values) throw new Error('同一个参数只能填写一次。');
      const raw=parts[i+1].trim().replace(/[,;]$/,'').replace(/^\s*-\s*(?=\[)/gm,'');
      const rows=arrays(raw);
      values[key]=rows.length===1?rows[0]:rows;
    }
    K=values.k; dist=values.dist;
  } else {
    const rows=arrays(text);
    const data=rows.length===1?rows[0]:rows;
    if(!Array.isArray(data)) throw new Error('请粘贴数组。');
    if(data.length===2 && data.every(Array.isArray)) [K,dist]=data;
    else if(data.length===4 && data.slice(0,3).every(row=>Array.isArray(row)&&row.length===3)) {
      K=data.slice(0,3); dist=data[3];
    } else if(data.length===9 || (data.length===3 && data.every(Array.isArray))) K=data;
    else dist=data;
  }
  const result={};
  const valid=n=>Number.isFinite(n) && Math.abs(n)<=1e6;
  if(K!==undefined){
    if(Array.isArray(K) && K.length===9 && K.every(valid)) K=[K.slice(0,3),K.slice(3,6),K.slice(6)];
    if(!Array.isArray(K)||K.length!==3||!K.every(row=>Array.isArray(row)&&row.length===3&&row.every(valid)))
      throw new Error('内参矩阵 K 需要 3 行 3 列，共 9 个有效数字。');
    if(K[0][0]<=0||K[1][1]<=0||K[2].join(',')!=='0,0,1') throw new Error('K 的两个焦距须为正，末行应为 [0, 0, 1]。');
    result.K=K;
  }
  if(dist!==undefined){
    if(!Array.isArray(dist)) throw new Error('畸变系数 dist 应为一组数字。');
    if(dist.length===1 || dist.every(v=>Array.isArray(v)&&v.length===1)) dist=dist.flat();
    if(!distSizes.includes(dist.length)||!dist.every(valid)) throw new Error('dist 需要 4、5、8、12 或 14 个有效数字。');
    result.dist=dist;
  }
  if(!result.K&&!result.dist) throw new Error('请粘贴 K 或 dist 数组。');
  return result;
}
