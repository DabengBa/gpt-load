import { parseGroupCollectionRouteQuery } from '../src/shared/routing/group-collection-route.ts'
import { normalizeGroupCollectionFilters } from '../src/shared/control/query-keys.ts'
import { projectGroupCollection } from '../src/shared/control/resources/groups.ts'
import {
  createImportRecoveryService,
  importRecoveryStorageKey,
  importRecoveryTtlMs,
} from '../src/shared/controllers/import-recovery.ts'
import { runGroupCollectionContractTests } from './verify-group-collection.test.mjs'

runGroupCollectionContractTests({
  parseGroupCollectionRouteQuery,
  normalizeGroupCollectionFilters,
  projectGroupCollection,
  createImportRecoveryService,
  importRecoveryStorageKey,
  importRecoveryTtlMs,
})
console.log('group-collection contract: PASS')
