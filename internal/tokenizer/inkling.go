package tokenizer

import (
	"regexp"
	"unicode"
	"unicode/utf8"
)

func (t *Tokenizer) VocabSize() int   { return len(t.tokens) }
func (t *Tokenizer) UseInklingSplit() { t.inkling = true }

// The first five alternatives of the checkpoint's o200k pre-tokenizer. The
// trailing whitespace alternatives need one-character lookahead, absent in RE2.
var inklingPiece = regexp.MustCompile(`^(?:[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\p{Z}\t-\r\x{0085}\p{L}\p{N}]+[\r\n/]*|[\p{Z}\t-\r\x{0085}]*[\r\n]+)`)

func inklingSplit(s string) int {
	if m := inklingPiece.FindStringIndex(s); m != nil {
		return m[1]
	}
	end, last := 0, 0
	for end < len(s) {
		r, n := utf8.DecodeRuneInString(s[end:])
		if !unicode.IsSpace(r) {
			break
		}
		last = end
		end += n
	}
	if end == 0 {
		_, size := utf8.DecodeRuneInString(s)
		return size
	}
	if end < len(s) && last > 0 {
		return last
	}
	return end
}
