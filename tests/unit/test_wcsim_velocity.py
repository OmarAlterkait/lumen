"""lumen-sim's WCSim photon-speed patch (tools/images/wcsim/wcsim_photon_velocity.patch) run on g4ref's glisur toy:
needs the lumen-sim image (Geant4 10.7.4 and WCSim installed with lumen's patches, its ``WCSim`` on the PATH). A
small Geant4 application links the installed libWCSimCore: WCSim's optical physics (its own copy of OpBoundary) and
``WCSimFixPhotonVelocity``, called first in every step as WCSim's stepping action does."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from test_g4ref import C_MM_NS, GDML


def _wcsim() -> Path | None:
    exe = shutil.which("WCSim")
    ok = exe and shutil.which("geant4-config") and shutil.which("root-config")
    return Path(exe).resolve().parent.parent if ok else None


def cfg(tool: str, *args: str) -> list[str]:
    """A ``*-config`` tool's flags."""
    return subprocess.run([tool, *args], check=True, capture_output=True, text=True).stdout.split()


pytestmark = [pytest.mark.slow, pytest.mark.skipif(_wcsim() is None, reason="needs WCSim (the lumen-sim image)")]

APP = r"""
#include <cstdio>
#include <cmath>
#include "G4RunManager.hh"
#include "G4GDMLParser.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VModularPhysicsList.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4PrimaryVertex.hh"
#include "G4PrimaryParticle.hh"
#include "G4Event.hh"
#include "G4Step.hh"
#include "G4Track.hh"
#include "G4OpticalPhoton.hh"
#include "G4SystemOfUnits.hh"
#include "Randomize.hh"
#include "G4EmStandardPhysics.hh"
#include "WCSimOpticalPhysics.hh"

void WCSimFixPhotonVelocity(const G4Step* step);

struct Det : G4VUserDetectorConstruction {
  G4VPhysicalVolume* world;
  explicit Det(G4VPhysicalVolume* w) : world(w) {}
  G4VPhysicalVolume* Construct() override { return world; }
};
struct Phys : G4VModularPhysicsList {
  Phys() {  // the EM constructor only for the electron and proton WCSim's scintillation's Birks table needs
    RegisterPhysics(new G4EmStandardPhysics());
    RegisterPhysics(new WCSimOpticalPhysics());
  }
};
// n photons of 2.95 eV, isotropic, from the coat's centre
struct Gun : G4VUserPrimaryGeneratorAction {
  int n;
  explicit Gun(int n_) : n(n_) {}
  void GeneratePrimaries(G4Event* ev) override {
    auto* v = new G4PrimaryVertex(G4ThreeVector(0, 0, -0.05 * mm), 0.);
    for (int i = 0; i < n; i++) {
      double c = 2 * G4UniformRand() - 1, s = std::sqrt(1 - c * c), f = 2 * M_PI * G4UniformRand();
      G4ThreeVector d(s * std::cos(f), s * std::sin(f), c);
      auto* p = new G4PrimaryParticle(G4OpticalPhoton::Definition());
      p->SetKineticEnergy(2.95 * eV); p->SetMomentumDirection(d);
      G4ThreeVector pol = d.orthogonal().unit().rotate(2 * M_PI * G4UniformRand(), d);
      p->SetPolarization(pol.x(), pol.y(), pol.z());
      v->SetPrimary(p);
    }
    ev->AddPrimaryVertex(v);
  }
};
// WCSim's order: the speed correction first; then a photon entering the sensor is recorded and killed
struct Stepping : G4UserSteppingAction {
  FILE* out;
  explicit Stepping(FILE* f) : out(f) {}
  void UserSteppingAction(const G4Step* step) override {
    WCSimFixPhotonVelocity(step);
    const G4StepPoint* post = step->GetPostStepPoint();
    if (post->GetStepStatus() != fGeomBoundary || !post->GetPhysicalVolume() ||
        post->GetPhysicalVolume()->GetName() != "sens") return;
    G4ThreeVector x = post->GetPosition();
    std::fprintf(out, "%.9g %.9g %.9g %.9g\n", post->GetGlobalTime() / ns, x.x() / mm, x.y() / mm, x.z() / mm);
    step->GetTrack()->SetTrackStatus(fStopAndKill);
  }
};

int main(int argc, char** argv) {
  G4Random::setTheSeed(1);
  G4GDMLParser gdml;
  gdml.Read(argv[1], false);
  FILE* out = std::fopen(argv[2], "w");
  auto* rm = new G4RunManager;
  rm->SetUserInitialization(new Det(gdml.GetWorldVolume()));
  rm->SetUserInitialization(new Phys);
  rm->SetUserAction(new Gun(std::atoi(argv[3])));
  rm->SetUserAction(new Stepping(out));
  rm->Initialize();
  rm->BeamOn(1);
  std::fclose(out);
  delete rm;
  return 0;
}
"""


def test_wcsim_light_leaving_a_glisur_coat_crosses_the_gas_at_the_gas_s_speed(tmp_path):
    """WCSim's port of g4ref's speed reset, on test_g4ref's toy: photons born in a TPB coat that leave it through a
    glisur ground border reach the sensor 1 m away at the gas's group velocity (c / 1.01). WCSim's OpBoundary (a copy
    of Geant4 10.7's) can refract, swap the media and then reflect in its facet loop, ending beyond the border with a
    reflection status; the patch's reset used to give such a photon the coat's speed, c / 1.67, across the gas."""
    wcsim = _wcsim()
    (tmp_path / "app.cc").write_text(APP)
    subprocess.run(["g++", "-O1", "-std=c++17", str(tmp_path / "app.cc"), "-o", str(tmp_path / "app"),
                    *cfg("geant4-config", "--cflags"), *cfg("root-config", "--cflags"), f"-I{wcsim}/include/WCSim",
                    f"-L{wcsim}/lib", "-lWCSimCore", "-lWCSimRoot", f"-Wl,-rpath,{wcsim}/lib",
                    *cfg("geant4-config", "--libs"), *cfg("root-config", "--libs"), "-lxerces-c"],
                   check=True, capture_output=True)  # fmt: skip
    (tmp_path / "toy.gdml").write_text(GDML)
    subprocess.run([str(tmp_path / "app"), str(tmp_path / "toy.gdml"), str(tmp_path / "hits.txt"), "200000"],
                   check=True, capture_output=True, cwd=tmp_path)  # fmt: skip
    t, x, y, z = np.loadtxt(tmp_path / "hits.txt", ndmin=2).T
    n_app = t * C_MM_NS / np.sqrt(x**2 + y**2 + (z + 0.05) ** 2)
    assert len(t) > 10000 and np.median(n_app) == pytest.approx(1.01, abs=0.005), (len(t), np.median(n_app))
    slow = int(np.sum(n_app > 1.3))
    assert slow == 0, f"{slow} of {len(t)} hits crossed the gas slower than c / 1.3 (max index {n_app.max():.3f})"
