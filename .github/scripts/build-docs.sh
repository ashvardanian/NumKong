#!/usr/bin/env bash
# Writes the symbol bundle unum.cloud renders: each binding's own tool output, or its sources where no tool emits one.
#
#     .github/scripts/build-docs.sh        # → build/numkong_docs_<version>.tar.gz
set -euo pipefail
version=$(cat VERSION)
name=numkong_docs_$version out=build/numkong_docs_$version
rm -rf "$out" && mkdir -p "$out"/{doxygen,headers,python,rust,swift,javascript,go,mojo} build/docs-scratch/library

rm -rf build/xml && (cd docs && doxygen conf.dox) && cp -r build/xml/. "$out/doxygen"
git ls-files ':(glob)c/numkong/**/*.h' ':(glob)cpp/numkong/**/*.hpp' ':(glob)include/numkong/**/*.h' \
    ':(glob)include/numkong/**/*.hpp' |
    xargs cp --parents -t "$out/headers"
griffe dump numkong --search python --no-inspection --docstyle google --full --output "$out/python/numkong.json"
cp python/numkong/__init__.pyi "$out/python/"
# Stable 1.100 emits rustdoc's JSON only behind `-Z unstable-options`, so this one step bootstraps it.
NUMKONG_LIBRARY_DIR=$PWD/build/docs-scratch/library RUSTC_BOOTSTRAP=1 \
    cargo rustdoc --lib -- -Z unstable-options --output-format json
cp "${CARGO_TARGET_DIR:-target}/doc/numkong.json" "$out/rust/"
swiftc -emit-module -emit-module-path build/docs-scratch/NumKong.swiftmodule -module-name NumKong \
    -package-name NumKong -parse-as-library -I c -I include \
    -emit-symbol-graph -emit-symbol-graph-dir "$out/swift" swift/*.swift
cp javascript/*.ts "$out/javascript/"
cp golang/*.go go.mod "$out/go/" && rm -f "$out"/go/*_test.go
# `mojo doc` needs only the compiler, not the environment `pixi.toml` builds the library in.
pixi exec -c conda-forge -c https://conda.modular.com/max --spec 'mojo>=1.3.0,<1.4' \
    mojo doc -o "$out/mojo/numkong.json" mojo/numkong
cp mojo/numkong/__init__.mojo "$out/mojo/"
# griffe, rustdoc, Mojo and Doxygen's body locations hold absolute paths, which would leak the build machine's directories.
sed -i "s|$PWD/||g; s|$PWD|.|g; s|$HOME|~|g" "$out/python/numkong.json" "$out/rust/numkong.json" \
    "$out/mojo/numkong.json" "$out"/swift/*.json "$out"/doxygen/*.xml
printf '{"project":"numkong","version":"%s","commit":"%s"}\n' "$version" "$(git rev-parse HEAD)" > "$out/manifest.json"
tar -czf "build/$name.tar.gz" -C build "$name"
