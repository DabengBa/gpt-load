export async function withCleanup<T>(action: () => Promise<T>, cleanup: () => void): Promise<T> {
  try {
    return await action()
  } finally {
    cleanup()
  }
}
