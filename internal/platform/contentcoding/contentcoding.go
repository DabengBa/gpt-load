package contentcoding

import (
	"bytes"
	"compress/gzip"
	"compress/zlib"
	"errors"
	"fmt"
	"io"
	"math"
	"strings"

	"github.com/andybalholm/brotli"
	"github.com/klauspost/compress/zstd"
)

type Encoding string

const (
	Identity Encoding = "identity"
	Gzip     Encoding = "gzip"
	Brotli   Encoding = "br"
	Deflate  Encoding = "deflate"
	Zstd     Encoding = "zstd"
)

const (
	SupportedRequestEncodings = "identity, gzip, br, deflate, zstd"
	ZstdHTTPMaxWindowBytes    = 8 << 20
)

var (
	ErrUnsupportedContentEncoding = errors.New("unsupported content encoding")
	ErrInvalidContentEncoding     = errors.New("invalid content encoding")
	ErrDecodedBodyTooLarge        = errors.New("decoded body exceeds size limit")
)

func ParseContentEncoding(values []string) (Encoding, error) {
	if len(values) == 0 {
		return Identity, nil
	}
	if len(values) != 1 {
		return "", ErrUnsupportedContentEncoding
	}

	value := strings.ToLower(strings.TrimSpace(values[0]))
	if value == "" || value == string(Identity) {
		return Identity, nil
	}
	if strings.Contains(value, ",") {
		return "", ErrUnsupportedContentEncoding
	}

	switch Encoding(value) {
	case Gzip, Brotli, Deflate, Zstd:
		return Encoding(value), nil
	default:
		return "", ErrUnsupportedContentEncoding
	}
}

func DecodeLimited(encoding Encoding, encoded []byte, limit int64) ([]byte, error) {
	var dst bytes.Buffer
	if err := DecodeLimitedTo(&dst, encoding, encoded, limit); err != nil {
		return nil, err
	}
	return dst.Bytes(), nil
}

// DecodeLimitedTo streams into dst. Discard partial output on error. In
// particular, destination failures are not invalid client encodings.
func DecodeLimitedTo(dst io.Writer, encoding Encoding, encoded []byte, limit int64) (result error) {
	if limit < 0 {
		return fmt.Errorf("decoded body limit must not be negative")
	}
	source := bytes.NewReader(encoded)
	if encoding == Identity {
		if int64(len(encoded)) > limit {
			return ErrDecodedBodyTooLarge
		}
		_, err := source.WriteTo(dst)
		return err
	}
	var decoded io.Reader
	switch encoding {
	case Gzip, Deflate:
		var rc io.ReadCloser
		var err error
		if encoding == Gzip {
			rc, err = gzip.NewReader(source)
		} else {
			rc, err = zlib.NewReader(source)
		}
		if err != nil {
			return invalidContentEncoding(err)
		}
		decoded = rc
		defer func() {
			if closeErr := rc.Close(); result == nil && closeErr != nil {
				result = invalidContentEncoding(closeErr)
			}
		}()
	case Brotli:
		if len(encoded) == 0 {
			return ErrInvalidContentEncoding
		}
		decoded = brotli.NewReader(source)
	case Zstd:
		if len(encoded) == 0 {
			return ErrInvalidContentEncoding
		}
		reader, err := zstd.NewReader(source,
			zstd.WithDecoderConcurrency(1),
			zstd.WithDecoderLowmem(true),
			zstd.WithDecoderMaxMemory(uint64(max(limit, int64(ZstdHTTPMaxWindowBytes)))),
			zstd.WithDecoderMaxWindow(ZstdHTTPMaxWindowBytes),
		)
		if err != nil {
			return invalidContentEncoding(err)
		}
		defer reader.Close()
		decoded = reader
	default:
		return ErrUnsupportedContentEncoding
	}
	if limit < math.MaxInt64 {
		decoded = io.LimitReader(decoded, limit+1)
	}
	n, err := io.Copy(dst, decodedReader{decoded})
	if err != nil {
		return err
	}
	if n > limit {
		return ErrDecodedBodyTooLarge
	}
	if encoding == Deflate && source.Len() != 0 {
		return ErrInvalidContentEncoding
	}
	return nil
}

type decodedReader struct{ io.Reader }

func (r decodedReader) Read(p []byte) (int, error) {
	n, err := r.Reader.Read(p)
	if err != nil && err != io.EOF {
		return n, invalidContentEncoding(err)
	}
	return n, err
}

func invalidContentEncoding(err error) error {
	return fmt.Errorf("%w: %v", ErrInvalidContentEncoding, err)
}
