// Package kernels carries the precompiled gfx906 code objects. Build them with build.sh;
// nothing is compiled or JIT-generated at run time.
package kernels

import _ "embed"

//go:embed inkling/libinkling.co
var Inkling []byte

//go:embed inkling/libinkling_prefill.co
var InklingPrefill []byte

//go:embed blit.co
var Blit []byte
