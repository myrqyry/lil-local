import {describe,expect,it} from 'vitest'
import {renderToStaticMarkup} from 'react-dom/server'
import {MediaPipeVisionPanel} from './MediaPipeVisionPanel'
describe('existing live vision workbench exposes conditioning models',()=>{
 it('allows opt-in selfie foreground masks without replacing the camera workflow',()=>{
  const html=renderToStaticMarkup(<MediaPipeVisionPanel/>)
  expect(html).toContain('value="person"')
  expect(html).toContain('Selfie')
  expect(html).toContain('value="depthV2"')
  expect(html).toContain('Depth Anything V2')
  expect(html).toContain('Start local vision')
  expect(html).toContain('Image for local vision analysis')
  expect(html).toContain('Still-image experiment workbench')
  expect(html).toContain('session memory only')
 })
})


it('integrated depth tool has no duplicate model selector or empty experiment area',()=>{
 const html=renderToStaticMarkup(<MediaPipeVisionPanel initialPreset="depthV2"/>)
 expect(html).not.toContain('id="vision-task"')
 expect(html).toContain('Depth execution backend')
 expect(html).toContain('<video hidden=""')
 expect(html).not.toContain('Still-image experiment workbench')
 expect(html).not.toContain('No inference results')
})
