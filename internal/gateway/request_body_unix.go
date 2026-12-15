//go:build unix

package gateway

import (
	"os"

	"golang.org/x/sys/unix"
)

func mapBody(file *os.File, size int) ([]byte, error) {
	return unix.Mmap(int(file.Fd()), 0, size, unix.PROT_READ, unix.MAP_PRIVATE)
}
func unmapBody(data []byte) { _ = unix.Munmap(data) }
