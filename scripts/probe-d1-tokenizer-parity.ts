/** Opt-in pinned tokenizer parity, not D1 ONNX graph/GPU qualification. */
import {createHash} from 'node:crypto'
import {createRequire} from 'node:module'
import {resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {adaptD1Tokenizer, D1_MODEL_ID, D1_MODEL_REVISION} from '../packages/decision-onnx/src/runtime'
import {encodeD1Text, type D1Question} from '../packages/decision-onnx/src/contract'

const require = createRequire(resolve('packages/decision-onnx/package.json'))
const imported = await import(pathToFileURL(require.resolve('@huggingface/transformers')).href)
const transformers = imported.AutoTokenizer ? imported : imported.default
const tokenizer = adaptD1Tokenizer(await transformers.AutoTokenizer.from_pretrained(D1_MODEL_ID, {
  revision: D1_MODEL_REVISION,
}))
const fixtures: Array<[string, D1Question]> = [
  ['Picture shows a cat', {type:'choice', instructions:'Which animal?', criteria:{cat:'feline', dog:'canine'}}],
  ['El cielo es azul. 日本語。 <|reserved_11|>', {type:'noul', instructions:'Is the sky blue?'}],
  ['long state '.repeat(180), {type:'choice', instructions:'Pick one', criteria:{a:'first', b:'second', c:'third'}}],
]
const outputs = fixtures.map(([state, question]) => encodeD1Text(tokenizer, state, question))
const digest = createHash('sha256').update(JSON.stringify(outputs, (_, value) =>
  typeof value === 'bigint' ? value.toString() : value)).digest('hex')
// Captured from the unmodified 3.8.1 package, same tokenizer revision and fixtures.
const baseline = '3e74812c4580eafc8e5ea07697e29ddd73fab4cde6dd7e5b7747ab9454d140dc'
if (digest !== baseline) throw new Error('D1 framing differs from 3.8.1: ' + digest)
console.log(JSON.stringify({version:transformers.env.version, revision:D1_MODEL_REVISION, digest,
  lengths:outputs.map(output=>output.ids.length), parity:true}))
