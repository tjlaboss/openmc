#include "openmc/tallies/filter_circumferential_expansion.h"

#include <cmath> // for atan2
#include <stdexcept>

#include <fmt/core.h>

#include "openmc/constants.h"
#include "openmc/error.h"
#include "openmc/surface.h"
#include "openmc/xml_interface.h"

namespace openmc {

void CircumferentialExpansionFilter::set_surface(int32_t surface_index)
{
  // Validate before mutating any member so a failed call leaves the filter
  // unchanged
  const auto* s = model::surfaces[surface_index].get();
  int axis;
  double c1, c2;
  if (auto* c = dynamic_cast<const SurfaceXCylinder*>(s)) {
    axis = 0;
    c1 = c->y0();
    c2 = c->z0();
  } else if (auto* c = dynamic_cast<const SurfaceYCylinder*>(s)) {
    axis = 1;
    c1 = c->x0();
    c2 = c->z0();
  } else if (auto* c = dynamic_cast<const SurfaceZCylinder*>(s)) {
    axis = 2;
    c1 = c->x0();
    c2 = c->y0();
  } else {
    throw std::runtime_error {
      "Circumferential expansion filter requires an axis-aligned cylinder."};
  }
  surface_index_ = surface_index;
  axis_ = axis;
  c1_ = c1;
  c2_ = c2;
}

std::string CircumferentialExpansionFilter::surface_label() const
{
  if (!has_surface())
    return "surface (unset)";
  return fmt::format("surface {}", model::surfaces[surface_index_]->id_);
}

double CircumferentialExpansionFilter::affine_transform(
  const Particle& p) const
{
  double a, b;
  if (axis_ == 0) {
    a = p.r().y - c1_;
    b = p.r().z - c2_;
  } else if (axis_ == 1) {
    a = p.r().x - c1_;
    b = p.r().z - c2_;
  } else {
    a = p.r().x - c1_;
    b = p.r().y - c2_;
  }
  double theta = std::atan2(b, a);
  if (theta < 0.0)
    theta += 2.0 * PI;
  return theta;
}

void CircumferentialExpansionFilter::from_xml(pugi::xml_node node)
{
  this->set_order(std::stoi(get_node_value(node, "order")));
  this->surface_from_xml(node);
}

void CircumferentialExpansionFilter::set_order(int order)
{
  throw std::logic_error {
    "This circumferential expansion filter is not parameterized by an order."};
}

void CircumferentialExpansionFilter::surface_from_xml(pugi::xml_node node)
{
  int32_t id = std::stoi(get_node_value(node, "surface"));
  auto search = model::surface_map.find(id);
  if (search == model::surface_map.end()) {
    throw std::runtime_error {
      fmt::format("Could not find surface {} specified on tally filter.", id)};
  }
  this->set_surface(search->second);
}

void CircumferentialExpansionFilter::to_statepoint(hid_t filter_group) const
{
  Filter::to_statepoint(filter_group);
  write_dataset(filter_group, "order", order_);
  // -1 indicates that no surface has been set
  write_dataset(filter_group, "surface",
    has_surface() ? model::surfaces[surface_index_]->id_ : C_NONE);
}

int circumferential_filter_set_surface_id(
  CircumferentialExpansionFilter* filt, int32_t surface_id)
{
  auto search = model::surface_map.find(surface_id);
  if (search == model::surface_map.end()) {
    set_errmsg(fmt::format(
      "Could not find surface {} specified on tally filter.", surface_id));
    return OPENMC_E_INVALID_ARGUMENT;
  }
  try {
    filt->set_surface(search->second);
  } catch (const std::runtime_error& e) {
    set_errmsg(e.what());
    return OPENMC_E_INVALID_ARGUMENT;
  }
  return 0;
}

int circumferential_filter_get_surface_id(
  const CircumferentialExpansionFilter* filt, int32_t* surface_id)
{
  if (!filt->has_surface()) {
    set_errmsg("Circumferential filter has no surface set.");
    return OPENMC_E_UNASSIGNED;
  }
  *surface_id = model::surfaces[filt->surface_index()]->id_;
  return 0;
}

} // namespace openmc
