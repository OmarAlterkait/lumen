# lumen-sim built on lumen's build steps rather than on a pushed lumen image, so that its own steps (the apt step)
# are cached across commits: a pushed lumen's digest changes with every commit's labels, and BuildKit keys a step on
# its base image's digest, whereas lumen's build steps are the same for every commit that leaves lumen's inputs alone.
# .github/workflows/images.yml checks that the lumen-sim it pushes starts with exactly the pushed lumen's layers.
#
#   TOOLCHAIN=ghcr.io/omaralterkait/lumen-sim-toolchain@sha256:<digest> \
#     docker buildx bake -f tools/images/docker-bake.hcl lumen-sim
variable "TOOLCHAIN" {
  default = "lumen-sim-toolchain"  # an image reference: the tool chain to copy from (by digest in CI)
}
variable "IMAGE_VERSION" {
  default = "unversioned"
}
variable "IMAGE_REVISION" {
  default = "unknown"
}

target "lumen" {
  context    = "."
  dockerfile = "tools/images/lumen/Dockerfile"
  platforms  = ["linux/amd64"]
  args       = { IMAGE_VERSION = IMAGE_VERSION, IMAGE_REVISION = IMAGE_REVISION }
}

target "lumen-sim" {
  context    = "."
  dockerfile = "tools/images/lumen-sim/Dockerfile"
  platforms  = ["linux/amd64"]
  args       = { IMAGE_VERSION = IMAGE_VERSION, IMAGE_REVISION = IMAGE_REVISION }
  contexts = {
    lumen                 = "target:lumen"
    "lumen-sim-toolchain" = "docker-image://${TOOLCHAIN}"
  }
}
