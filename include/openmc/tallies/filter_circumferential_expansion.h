#ifndef OPENMC_TALLIES_FILTER_CIRCUMFERENTIAL_EXPANSION_H
#define OPENMC_TALLIES_FILTER_CIRCUMFERENTIAL_EXPANSION_H

#include <cstdint>
#include <string>

#include "openmc/constants.h"
#include "openmc/tallies/filter.h"

namespace openmc {

//==============================================================================
//! Abstract base class for filters that expand a particle's azimuthal
//! position about an axis-aligned cylinder in some functional basis.
//==============================================================================

class CircumferentialExpansionFilter : public Filter {
public:
  //----------------------------------------------------------------------------
  // Constructors, destructors

  ~CircumferentialExpansionFilter() = default;

  //----------------------------------------------------------------------------
  // Methods

  void from_xml(pugi::xml_node node) override;

  void to_statepoint(hid_t filter_group) const override;

  //----------------------------------------------------------------------------
  // Accessors

  int order() const { return order_; }

  //! Set the expansion order and the corresponding number of bins.
  //! Expansions that are not parameterized by an order (e.g., B-splines) do
  //! not override this, and the default implementation throws.
  virtual void set_order(int order);

  int32_t surface_index() const { return surface_index_; }
  void set_surface(int32_t surface_index);

  //! Whether a surface has been set
  bool has_surface() const { return surface_index_ != C_NONE; }

protected:
  //----------------------------------------------------------------------------
  // Methods

  //! Read the <surface> element and set the surface
  void surface_from_xml(pugi::xml_node node);

  //! Label fragment for the surface, e.g. "surface 3" or "surface (unset)"
  std::string surface_label() const;

  //! Map the azimuthal angle about the cylinder onto this filter's domain.
  double affine_transform(const Particle& p) const;

  //----------------------------------------------------------------------------
  // Data members

  int order_ {0};

  //! Index of the cylinder surface in model::surfaces.
  int32_t surface_index_ {C_NONE};

  //! Perpendicular axis (0 = x, 1 = y, 2 = z) and in-plane center, cached from
  //! the cylinder when the surface is set.
  int axis_ {2};
  double c1_ {0.0};
  double c2_ {0.0};
};

//! C API helpers shared by the circumferential filter subclasses. Both return
//! an OpenMC error code and set the error message on failure.
int circumferential_filter_set_surface_id(
  CircumferentialExpansionFilter* filt, int32_t surface_id);
int circumferential_filter_get_surface_id(
  const CircumferentialExpansionFilter* filt, int32_t* surface_id);

} // namespace openmc
#endif // OPENMC_TALLIES_FILTER_CIRCUMFERENTIAL_EXPANSION_H
