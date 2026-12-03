#!/usr/bin/env bash
set -euo pipefail
version=2.19.2
runtime_dir=${SEARCH_RUNTIME:-"$PWD/.artifacts/native"}
mkdir -p "$runtime_dir"
runtime_dir=$(cd "$runtime_dir" && pwd)
name="opensearch-$version-linux-x64.tar.gz"
base="https://artifacts.opensearch.org/releases/bundle/opensearch/$version"
if [[ ! -x "$runtime_dir/opensearch-$version/bin/opensearch" ]]; then
  (cd "$runtime_dir"
   curl -fL --retry 2 -o "$name" "$base/$name"
   curl -fL --retry 2 -o SHA512 "$base/$name.sha512"
   sha512sum -c SHA512
   tar -xzf "$name")
fi
export OPENSEARCH_JAVA_OPTS="-Xms512m -Xmx512m -XX:ActiveProcessorCount=2"
exec "$runtime_dir/opensearch-$version/bin/opensearch" -Ecluster.name=retail-search-lab -Enode.name=retail-1 -Enetwork.host=127.0.0.1 -Ehttp.port=9200 -Ediscovery.type=single-node -Eplugins.security.disabled=true
