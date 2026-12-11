import * as affinity from '../src/shared/domain/monitor/request-log-affinity.ts'
import { runRequestLogAffinityContractTests } from './verify-request-log-affinity.test.mjs'

runRequestLogAffinityContractTests(affinity)
console.log('request-log-affinity contract: PASS')
