package main

import (
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"path/filepath"

	"lfm3-1.7b-mi50/internal/inkling"
	"lfm3-1.7b-mi50/internal/server"
	"lfm3-1.7b-mi50/internal/tokenizer"
)

func main() {
	dir := flag.String("model", "/models/inkling-2-mini", "mounted Inkling KFD pack")
	addr := flag.String("listen", "127.0.0.1:8000", "HTTP listen address")
	flag.Parse()
	raw, err := os.ReadFile(filepath.Join(*dir, "tokenizer.json"))
	if err != nil {
		log.Fatal(err)
	}
	packed, err := tokenizer.Compile(raw)
	if err != nil {
		log.Fatal(err)
	}
	tok, err := tokenizer.Load(packed)
	if err != nil {
		log.Fatal(err)
	}
	e, err := inkling.Open(*dir)
	if err != nil {
		log.Fatal(err)
	}
	defer e.Close()
	s := server.NewInkling(e, tok, e.Context())
	fmt.Fprintf(os.Stderr, "Inkling-2-Mini gfx906 KFD with DFlash2 listening on %s\n", *addr)
	log.Fatal(http.ListenAndServe(*addr, s.Handler()))
}
