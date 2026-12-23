import {defineConfig} from 'vite'
import {readFileSync} from 'node:fs'

export default defineConfig({
 plugins:[{
  name:'ubms-attributions',
  generateBundle(){
   const files=['@fontsource-variable/inter/LICENSE','@fontsource-variable/jetbrains-mono/LICENSE',
    '@fontsource/barlow-condensed/LICENSE',
    'lucide-react/LICENSE','react/LICENSE','react-dom/LICENSE','scheduler/LICENSE']
   const source=files.map(f=>f+'\n'+readFileSync('node_modules/'+f,'utf8')).join('\n\n')
   this.emitFile({type:'asset',fileName:'assets/licenses.txt',source})
  }
 }]
})
