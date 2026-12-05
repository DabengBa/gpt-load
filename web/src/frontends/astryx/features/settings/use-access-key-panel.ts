import { useAccessKeyCollection } from './use-access-key-collection'
import { useAccessKeyOperations } from './use-access-key-operations'

export function useAccessKeyPanel() {
  const collection = useAccessKeyCollection()
  const operations = useAccessKeyOperations(collection)
  return { ...collection, ...operations }
}
