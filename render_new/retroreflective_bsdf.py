"""Retroreflective BSDF for Mitsuba 3 (matches Chrono RetroreflectiveBSDF)."""

from __future__ import annotations

import drjit as dr
import mitsuba as mi

_REGISTERED = False
_ALIGN_EPS = 0.999


class RetroreflectiveBSDF(mi.BSDF):
    """
    Ideal retroreflector: outgoing direction equals incoming (Mitsuba: wo = wi).
    Chrono reference: sample.wi = sample.wo; pdf = cos(theta_i) when aligned.
    Uses SmoothReflection so NLOS hidden-geometry connections can eval/pdf the BSDF.
    """

    def __init__(self, props):
        super().__init__(props)
        if props.has_property("reflectance"):
            self.reflectance = mi.Color3f(props["reflectance"])
        else:
            self.reflectance = mi.Color3f(0.96, 0.97, 0.52)
        self.m_flags = mi.BSDFFlags.Reflection | mi.BSDFFlags.Smooth | mi.BSDFFlags.FrontSide
        self.m_components = [self.m_flags]

    def _aligned(self, wi, wo):
        return dr.dot(wi, wo) > _ALIGN_EPS

    def _retro_value(self, si, wo, active):
        cos_theta_i = mi.Frame3f.cos_theta(si.wi)
        cos_theta_o = mi.Frame3f.cos_theta(wo)
        aligned = self._aligned(si.wi, wo)
        valid = active & (cos_theta_i > 0.0) & (cos_theta_o > 0.0) & aligned
        return dr.select(valid, mi.Color3f(self.reflectance), mi.Color3f(0.0))

    def _retro_pdf(self, si, wo, active):
        cos_theta_i = mi.Frame3f.cos_theta(si.wi)
        aligned = self._aligned(si.wi, wo)
        valid = active & (cos_theta_i > 0.0) & aligned
        return dr.select(valid, cos_theta_i, 0.0)

    def sample(self, ctx, si, sample1, sample2, active):
        cos_theta_i = mi.Frame3f.cos_theta(si.wi)
        active &= cos_theta_i > 0.0

        bs = mi.BSDFSample3f()
        bs.wo = si.wi
        bs.pdf = dr.select(active, cos_theta_i, 0.0)
        bs.sampled_component = mi.UInt32(0)
        bs.sampled_type = mi.UInt32(+mi.BSDFFlags.Reflection | +mi.BSDFFlags.Smooth)
        bs.eta = 1.0
        value = dr.select(active, mi.Color3f(self.reflectance), mi.Color3f(0.0))
        return bs, value

    def eval(self, ctx, si, wo, active):
        return self._retro_value(si, wo, active)

    def pdf(self, ctx, si, wo, active):
        return self._retro_pdf(si, wo, active)

    def eval_pdf(self, ctx, si, wo, active):
        value = self._retro_value(si, wo, active)
        pdf = self._retro_pdf(si, wo, active)
        return value, pdf

    def to_string(self):
        return f"RetroreflectiveBSDF[reflectance={self.reflectance}]"


def register_retroreflective_bsdf() -> None:
    global _REGISTERED
    if not _REGISTERED:
        mi.register_bsdf("retroreflective", lambda props: RetroreflectiveBSDF(props))
        _REGISTERED = True


def retroreflective_bsdf_dict(reflectance=None) -> dict:
    register_retroreflective_bsdf()
    d: dict = {"type": "retroreflective"}
    if reflectance is not None:
        d["reflectance"] = {"type": "rgb", "value": reflectance}
    return d
