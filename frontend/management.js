import {onBeforeUnmount} from 'vue';
import {useRouter} from 'vue-router';

export const taskLabels={pole:'立柱分析',marker:'支架分析'};
export const isFile=d=>!d.url.includes('://') && d.url!=='@configured';
export const randomId=()=>Array.from(crypto.getRandomValues(new Uint8Array(16)),b=>b.toString(16).padStart(2,'0')).join('');

// App.vue switches pages directly rather than rendering them in a RouterView.
export function guardEdits(dirty, message){
 const remove=useRouter().beforeEach(to=>to.path==='/login'||!dirty.value||confirm(message));
 onBeforeUnmount(remove);
}
