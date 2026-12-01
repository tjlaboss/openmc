from collections.abc import Mapping
from ctypes import c_int, c_int32, c_double, c_char_p, c_bool, POINTER, \
    create_string_buffer, c_size_t
from weakref import WeakValueDictionary

import numpy as np
from numpy.ctypeslib import as_array

from openmc.exceptions import AllocationError, InvalidIDError
from openmc.data.function import INTERPOLATION_SCHEME
from openmc import ParticleType
from . import _dll
from .core import _FortranObjectWithID
from .error import _error_handler
from .material import Material
from .mesh import _get_mesh


__all__ = [
    'Filter', 'AzimuthalFilter', 'CellFilter', 'CellbornFilter', 'CellfromFilter',
    'CellInstanceFilter', 'CollisionFilter', 'DistribcellFilter', 'DelayedGroupFilter',
    'EnergyFilter', 'EnergyoutFilter', 'EnergyFunctionFilter', 'LegendreFilter',
    'MaterialFilter', 'MaterialFromFilter', 'MeshFilter', 'MeshBornFilter',
    'MeshMaterialFilter', 'MeshSurfaceFilter', 'MuFilter', 'MuSurfaceFilter',
    'ParentNuclideFilter', 'ParticleFilter', 'ParticleProductionFilter', 'PolarFilter',
    'ReactionFilter', 'SphericalHarmonicsFilter',
    'SpatialBSplineFilter', 'SpatialChebyshevFilter', 'SpatialFourierFilter',
    'SpatialLegendreFilter', 'CircumferentialBSplineFilter',
    'CircumferentialChebyshevFilter', 'CircumferentialFourierFilter',
    'CircumferentialLegendreFilter',
    'SurfaceFilter', 'TimeFilter', 'UniverseFilter', 'WeightFilter', 'ZernikeFilter',
    'ZernikeRadialFilter', 'filters'
]

# Tally functions
_dll.openmc_cell_filter_get_bins.argtypes = [
    c_int32, POINTER(POINTER(c_int32)), POINTER(c_int32)]
_dll.openmc_cell_filter_get_bins.restype = c_int
_dll.openmc_cell_filter_get_bins.errcheck = _error_handler
_dll.openmc_energy_filter_get_bins.argtypes = [
    c_int32, POINTER(POINTER(c_double)), POINTER(c_size_t)]
_dll.openmc_energy_filter_get_bins.restype = c_int
_dll.openmc_energy_filter_get_bins.errcheck = _error_handler
_dll.openmc_energy_filter_set_bins.argtypes = [c_int32, c_size_t, POINTER(c_double)]
_dll.openmc_energy_filter_set_bins.restype = c_int
_dll.openmc_energy_filter_set_bins.errcheck = _error_handler
_dll.openmc_energyfunc_filter_set_data.restype = c_int
_dll.openmc_energyfunc_filter_set_data.errcheck = _error_handler
_dll.openmc_energyfunc_filter_set_data.argtypes = [
    c_int32, c_size_t, POINTER(c_double), POINTER(c_double)]
_dll.openmc_energyfunc_filter_get_energy.resttpe = c_int
_dll.openmc_energyfunc_filter_get_energy.errcheck = _error_handler
_dll.openmc_energyfunc_filter_get_energy.argtypes = [
    c_int32, POINTER(c_size_t), POINTER(POINTER(c_double))]
_dll.openmc_energyfunc_filter_get_y.resttpe = c_int
_dll.openmc_energyfunc_filter_get_y.errcheck = _error_handler
_dll.openmc_energyfunc_filter_get_y.argtypes = [
    c_int32, POINTER(c_size_t), POINTER(POINTER(c_double))]
_dll.openmc_energyfunc_filter_get_interpolation.resttpe = c_int
_dll.openmc_energyfunc_filter_get_interpolation.errcheck = _error_handler
_dll.openmc_energyfunc_filter_get_interpolation.argtypes = [c_int32, POINTER(c_int)]
_dll.openmc_energyfunc_filter_set_interpolation.resttpe = c_int
_dll.openmc_energyfunc_filter_set_interpolation.errcheck = _error_handler
_dll.openmc_energyfunc_filter_set_interpolation.argtypes = [c_int32, c_char_p]
_dll.openmc_filter_get_id.argtypes = [c_int32, POINTER(c_int32)]
_dll.openmc_filter_get_id.restype = c_int
_dll.openmc_filter_get_id.errcheck = _error_handler
_dll.openmc_filter_get_num_bins.argtypes = [c_int32, POINTER(c_int)]
_dll.openmc_filter_get_num_bins.restype = c_int
_dll.openmc_filter_get_num_bins.errchck = _error_handler
_dll.openmc_filter_get_type.argtypes = [c_int32, c_char_p]
_dll.openmc_filter_get_type.restype = c_int
_dll.openmc_filter_get_type.errcheck = _error_handler
_dll.openmc_filter_set_id.argtypes = [c_int32, c_int32]
_dll.openmc_filter_set_id.restype = c_int
_dll.openmc_filter_set_id.errcheck = _error_handler
_dll.openmc_get_filter_index.argtypes = [c_int32, POINTER(c_int32)]
_dll.openmc_get_filter_index.restype = c_int
_dll.openmc_get_filter_index.errcheck = _error_handler
_dll.openmc_legendre_filter_get_order.argtypes = [c_int32, POINTER(c_int)]
_dll.openmc_legendre_filter_get_order.restype = c_int
_dll.openmc_legendre_filter_get_order.errcheck = _error_handler
_dll.openmc_legendre_filter_set_order.argtypes = [c_int32, c_int]
_dll.openmc_legendre_filter_set_order.restype = c_int
_dll.openmc_legendre_filter_set_order.errcheck = _error_handler
_dll.openmc_material_filter_get_bins.argtypes = [
    c_int32, POINTER(POINTER(c_int32)), POINTER(c_size_t)]
_dll.openmc_material_filter_get_bins.restype = c_int
_dll.openmc_material_filter_get_bins.errcheck = _error_handler
_dll.openmc_material_filter_set_bins.argtypes = [c_int32, c_size_t, POINTER(c_int32)]
_dll.openmc_material_filter_set_bins.restype = c_int
_dll.openmc_material_filter_set_bins.errcheck = _error_handler
_dll.openmc_mesh_filter_get_mesh.argtypes = [c_int32, POINTER(c_int32)]
_dll.openmc_mesh_filter_get_mesh.restype = c_int
_dll.openmc_mesh_filter_get_mesh.errcheck = _error_handler
_dll.openmc_mesh_filter_set_mesh.argtypes = [c_int32, c_int32]
_dll.openmc_mesh_filter_set_mesh.restype = c_int
_dll.openmc_mesh_filter_set_mesh.errcheck = _error_handler
_dll.openmc_mesh_filter_get_translation.argtypes = [c_int32, POINTER(c_double*3)]
_dll.openmc_mesh_filter_get_translation.restype = c_int
_dll.openmc_mesh_filter_get_translation.errcheck = _error_handler
_dll.openmc_mesh_filter_set_translation.argtypes = [c_int32, POINTER(c_double*3)]
_dll.openmc_mesh_filter_set_translation.restype = c_int
_dll.openmc_mesh_filter_set_translation.errcheck = _error_handler
_dll.openmc_mesh_filter_get_rotation.argtypes = [c_int32, POINTER(c_double),
    POINTER(c_size_t)]
_dll.openmc_mesh_filter_get_rotation.restype = c_int
_dll.openmc_mesh_filter_get_rotation.errcheck = _error_handler
_dll.openmc_mesh_filter_set_rotation.argtypes = [
    c_int32, POINTER(c_double), c_size_t]
_dll.openmc_mesh_filter_set_rotation.restype = c_int
_dll.openmc_mesh_filter_set_rotation.errcheck = _error_handler
_dll.openmc_meshborn_filter_get_mesh.argtypes = [c_int32, POINTER(c_int32)]
_dll.openmc_meshborn_filter_get_mesh.restype = c_int
_dll.openmc_meshborn_filter_get_mesh.errcheck = _error_handler
_dll.openmc_meshborn_filter_set_mesh.argtypes = [c_int32, c_int32]
_dll.openmc_meshborn_filter_set_mesh.restype = c_int
_dll.openmc_meshborn_filter_set_mesh.errcheck = _error_handler
_dll.openmc_meshborn_filter_get_translation.argtypes = [c_int32, POINTER(c_double*3)]
_dll.openmc_meshborn_filter_get_translation.restype = c_int
_dll.openmc_meshborn_filter_get_translation.errcheck = _error_handler
_dll.openmc_meshborn_filter_set_translation.argtypes = [c_int32, POINTER(c_double*3)]
_dll.openmc_meshborn_filter_set_translation.restype = c_int
_dll.openmc_meshborn_filter_set_translation.errcheck = _error_handler
_dll.openmc_meshsurface_filter_get_mesh.argtypes = [c_int32, POINTER(c_int32)]
_dll.openmc_meshsurface_filter_get_mesh.restype = c_int
_dll.openmc_meshsurface_filter_get_mesh.errcheck = _error_handler
_dll.openmc_meshsurface_filter_set_mesh.argtypes = [c_int32, c_int32]
_dll.openmc_meshsurface_filter_set_mesh.restype = c_int
_dll.openmc_meshsurface_filter_set_mesh.errcheck = _error_handler
_dll.openmc_meshsurface_filter_get_translation.argtypes = [c_int32, POINTER(c_double*3)]
_dll.openmc_meshsurface_filter_get_translation.restype = c_int
_dll.openmc_meshsurface_filter_get_translation.errcheck = _error_handler
_dll.openmc_meshsurface_filter_set_translation.argtypes = [c_int32, POINTER(c_double*3)]
_dll.openmc_meshsurface_filter_set_translation.restype = c_int
_dll.openmc_meshsurface_filter_set_translation.errcheck = _error_handler
_dll.openmc_new_filter.argtypes = [c_char_p, POINTER(c_int32)]
_dll.openmc_new_filter.restype = c_int
_dll.openmc_new_filter.errcheck = _error_handler
_dll.openmc_particle_filter_get_bins.argtypes = [c_int32, POINTER(c_int32)]
_dll.openmc_particle_filter_get_bins.restype = c_int
_dll.openmc_particle_filter_get_bins.errcheck = _error_handler

# B-spline filters
_dll.openmc_spatial_bspline_filter_get_axis.argtypes = [c_int32, POINTER(c_int)]
_dll.openmc_spatial_bspline_filter_get_axis.restype = c_int
_dll.openmc_spatial_bspline_filter_get_axis.errcheck = _error_handler
_dll.openmc_spatial_bspline_filter_set_axis.argtypes = [c_int32, c_int]
_dll.openmc_spatial_bspline_filter_set_axis.restype = c_int
_dll.openmc_spatial_bspline_filter_set_axis.errcheck = _error_handler
_dll.openmc_spatial_bspline_filter_get_degree.argtypes = [c_int32, POINTER(c_int)]
_dll.openmc_spatial_bspline_filter_get_degree.restype = c_int
_dll.openmc_spatial_bspline_filter_get_degree.errcheck = _error_handler
_dll.openmc_spatial_bspline_filter_get_knots.argtypes = [
    c_int32, POINTER(POINTER(c_double)), POINTER(c_size_t)]
_dll.openmc_spatial_bspline_filter_get_knots.restype = c_int
_dll.openmc_spatial_bspline_filter_get_knots.errcheck = _error_handler
_dll.openmc_spatial_bspline_filter_get_periodic.argtypes = [c_int32, POINTER(c_bool)]
_dll.openmc_spatial_bspline_filter_get_periodic.restype = c_int
_dll.openmc_spatial_bspline_filter_get_periodic.errcheck = _error_handler
_dll.openmc_spatial_bspline_filter_set_basis.argtypes = [
    c_int32, c_int, c_size_t, POINTER(c_double), c_bool]
_dll.openmc_spatial_bspline_filter_set_basis.restype = c_int
_dll.openmc_spatial_bspline_filter_set_basis.errcheck = _error_handler
_dll.openmc_circumferential_bspline_filter_get_degree.argtypes = [
    c_int32, POINTER(c_int)]
_dll.openmc_circumferential_bspline_filter_get_degree.restype = c_int
_dll.openmc_circumferential_bspline_filter_get_degree.errcheck = _error_handler
_dll.openmc_circumferential_bspline_filter_get_knots.argtypes = [
    c_int32, POINTER(POINTER(c_double)), POINTER(c_size_t)]
_dll.openmc_circumferential_bspline_filter_get_knots.restype = c_int
_dll.openmc_circumferential_bspline_filter_get_knots.errcheck = _error_handler
_dll.openmc_circumferential_bspline_filter_get_surface.argtypes = [
    c_int32, POINTER(c_int32)]
_dll.openmc_circumferential_bspline_filter_get_surface.restype = c_int
_dll.openmc_circumferential_bspline_filter_get_surface.errcheck = _error_handler
_dll.openmc_circumferential_bspline_filter_set_surface.argtypes = [c_int32, c_int32]
_dll.openmc_circumferential_bspline_filter_set_surface.restype = c_int
_dll.openmc_circumferential_bspline_filter_set_surface.errcheck = _error_handler
_dll.openmc_circumferential_bspline_filter_set_basis.argtypes = [
    c_int32, c_int, c_size_t, POINTER(c_double)]
_dll.openmc_circumferential_bspline_filter_set_basis.restype = c_int
_dll.openmc_circumferential_bspline_filter_set_basis.errcheck = _error_handler

# Spatial filter axis/min/max parameters
for _name in ('fourier', 'chebyshev', 'legendre'):
    _get = getattr(_dll, f'openmc_spatial_{_name}_filter_get_params')
    _get.argtypes = [c_int32, POINTER(c_int), POINTER(c_double), POINTER(c_double)]
    _get.restype = c_int
    _get.errcheck = _error_handler
    _set = getattr(_dll, f'openmc_spatial_{_name}_filter_set_params')
    _set.argtypes = [c_int32, POINTER(c_int), POINTER(c_double), POINTER(c_double)]
    _set.restype = c_int
    _set.errcheck = _error_handler

_dll.openmc_circumferential_fourier_filter_get_order.argtypes = [c_int32, POINTER(c_int)]
_dll.openmc_circumferential_fourier_filter_get_order.restype = c_int
_dll.openmc_circumferential_fourier_filter_get_order.errcheck = _error_handler
_dll.openmc_circumferential_fourier_filter_set_order.argtypes = [c_int32, c_int]
_dll.openmc_circumferential_fourier_filter_set_order.restype = c_int
_dll.openmc_circumferential_fourier_filter_set_order.errcheck = _error_handler
_dll.openmc_circumferential_fourier_filter_get_surface.argtypes = [c_int32, POINTER(c_int32)]
_dll.openmc_circumferential_fourier_filter_get_surface.restype = c_int
_dll.openmc_circumferential_fourier_filter_get_surface.errcheck = _error_handler
_dll.openmc_circumferential_fourier_filter_set_surface.argtypes = [c_int32, c_int32]
_dll.openmc_circumferential_fourier_filter_set_surface.restype = c_int
_dll.openmc_circumferential_fourier_filter_set_surface.errcheck = _error_handler
_dll.openmc_spatial_fourier_filter_get_order.argtypes = [c_int32, POINTER(c_int)]
_dll.openmc_spatial_fourier_filter_get_order.restype = c_int
_dll.openmc_spatial_fourier_filter_get_order.errcheck = _error_handler
_dll.openmc_spatial_fourier_filter_set_order.argtypes = [c_int32, c_int]
_dll.openmc_spatial_fourier_filter_set_order.restype = c_int
_dll.openmc_spatial_fourier_filter_set_order.errcheck = _error_handler

_dll.openmc_circumferential_chebyshev_filter_get_order.argtypes = [c_int32, POINTER(c_int)]
_dll.openmc_circumferential_chebyshev_filter_get_order.restype = c_int
_dll.openmc_circumferential_chebyshev_filter_get_order.errcheck = _error_handler
_dll.openmc_circumferential_chebyshev_filter_set_order.argtypes = [c_int32, c_int]
_dll.openmc_circumferential_chebyshev_filter_set_order.restype = c_int
_dll.openmc_circumferential_chebyshev_filter_set_order.errcheck = _error_handler
_dll.openmc_circumferential_chebyshev_filter_get_surface.argtypes = [c_int32, POINTER(c_int32)]
_dll.openmc_circumferential_chebyshev_filter_get_surface.restype = c_int
_dll.openmc_circumferential_chebyshev_filter_get_surface.errcheck = _error_handler
_dll.openmc_circumferential_chebyshev_filter_set_surface.argtypes = [c_int32, c_int32]
_dll.openmc_circumferential_chebyshev_filter_set_surface.restype = c_int
_dll.openmc_circumferential_chebyshev_filter_set_surface.errcheck = _error_handler
_dll.openmc_spatial_chebyshev_filter_get_order.argtypes = [c_int32, POINTER(c_int)]
_dll.openmc_spatial_chebyshev_filter_get_order.restype = c_int
_dll.openmc_spatial_chebyshev_filter_get_order.errcheck = _error_handler
_dll.openmc_spatial_chebyshev_filter_set_order.argtypes = [c_int32, c_int]
_dll.openmc_spatial_chebyshev_filter_set_order.restype = c_int
_dll.openmc_spatial_chebyshev_filter_set_order.errcheck = _error_handler

_dll.openmc_circumferential_legendre_filter_get_order.argtypes = [c_int32, POINTER(c_int)]
_dll.openmc_circumferential_legendre_filter_get_order.restype = c_int
_dll.openmc_circumferential_legendre_filter_get_order.errcheck = _error_handler
_dll.openmc_circumferential_legendre_filter_set_order.argtypes = [c_int32, c_int]
_dll.openmc_circumferential_legendre_filter_set_order.restype = c_int
_dll.openmc_circumferential_legendre_filter_set_order.errcheck = _error_handler
_dll.openmc_circumferential_legendre_filter_get_surface.argtypes = [c_int32, POINTER(c_int32)]
_dll.openmc_circumferential_legendre_filter_get_surface.restype = c_int
_dll.openmc_circumferential_legendre_filter_get_surface.errcheck = _error_handler
_dll.openmc_circumferential_legendre_filter_set_surface.argtypes = [c_int32, c_int32]
_dll.openmc_circumferential_legendre_filter_set_surface.restype = c_int
_dll.openmc_circumferential_legendre_filter_set_surface.errcheck = _error_handler
_dll.openmc_spatial_legendre_filter_get_order.argtypes = [c_int32, POINTER(c_int)]
_dll.openmc_spatial_legendre_filter_get_order.restype = c_int
_dll.openmc_spatial_legendre_filter_get_order.errcheck = _error_handler
_dll.openmc_spatial_legendre_filter_set_order.argtypes = [c_int32, c_int]
_dll.openmc_spatial_legendre_filter_set_order.restype = c_int
_dll.openmc_spatial_legendre_filter_set_order.errcheck = _error_handler

_dll.openmc_sphharm_filter_get_order.argtypes = [c_int32, POINTER(c_int)]
_dll.openmc_sphharm_filter_get_order.restype = c_int
_dll.openmc_sphharm_filter_get_order.errcheck = _error_handler
_dll.openmc_sphharm_filter_set_order.argtypes = [c_int32, c_int]
_dll.openmc_sphharm_filter_set_order.restype = c_int
_dll.openmc_sphharm_filter_set_order.errcheck = _error_handler
_dll.openmc_zernike_filter_get_order.argtypes = [c_int32, POINTER(c_int)]
_dll.openmc_zernike_filter_get_order.restype = c_int
_dll.openmc_zernike_filter_get_order.errcheck = _error_handler
_dll.openmc_zernike_filter_set_order.argtypes = [c_int32, c_int]
_dll.openmc_zernike_filter_set_order.restype = c_int
_dll.openmc_zernike_filter_set_order.errcheck = _error_handler
_dll.tally_filters_size.restype = c_size_t

class Filter(_FortranObjectWithID):
    __instances = WeakValueDictionary()

    def __new__(cls, obj=None, uid=None, new=True, index=None):
        mapping = filters
        if index is None:
            if new:
                # Determine ID to assign
                if uid is None:
                    uid = max(mapping, default=0) + 1
                else:
                    if uid in mapping:
                        raise AllocationError('A filter with ID={} has already '
                                              'been allocated.'.format(uid))

                # Set the filter type -- note that the filter_type attribute
                # only exists on subclasses!
                index = c_int32()
                _dll.openmc_new_filter(cls.filter_type.encode(), index)
                index = index.value
            else:
                index = mapping[uid]._index

        if index not in cls.__instances:
            instance = super().__new__(cls)
            instance._index = index
            if uid is not None:
                instance.id = uid
            cls.__instances[index] = instance

        return cls.__instances[index]

    @property
    def id(self):
        filter_id = c_int32()
        _dll.openmc_filter_get_id(self._index, filter_id)
        return filter_id.value

    @id.setter
    def id(self, filter_id):
        _dll.openmc_filter_set_id(self._index, filter_id)

    @property
    def n_bins(self):
        n = c_int()
        _dll.openmc_filter_get_num_bins(self._index, n)
        return n.value


class EnergyFilter(Filter):
    filter_type = 'energy'

    def __init__(self, bins=None, uid=None, new=True, index=None):
        super().__init__(uid, new, index)
        if bins is not None:
            self.bins = bins

    @property
    def bins(self):
        energies = POINTER(c_double)()
        n = c_size_t()
        _dll.openmc_energy_filter_get_bins(self._index, energies, n)
        return as_array(energies, (n.value,))

    @bins.setter
    def bins(self, bins):
        # Get numpy array as a double*
        energies = np.asarray(bins)
        energies_p = energies.ctypes.data_as(POINTER(c_double))

        _dll.openmc_energy_filter_set_bins(
            self._index, len(energies), energies_p)


class CollisionFilter(Filter):
    filter_type = 'collision'


class EnergyoutFilter(EnergyFilter):
    filter_type = 'energyout'


class AzimuthalFilter(Filter):
    filter_type = 'azimuthal'


class CellFilter(Filter):
    filter_type = 'cell'

    @property
    def bins(self):
        cells = POINTER(c_int32)()
        n = c_int32()
        _dll.openmc_cell_filter_get_bins(self._index, cells, n)
        return as_array(cells, (n.value,))


class CellbornFilter(Filter):
    filter_type = 'cellborn'


class CellfromFilter(Filter):
    filter_type = 'cellfrom'


class CellInstanceFilter(Filter):
    filter_type = 'cellinstance'


class DelayedGroupFilter(Filter):
    filter_type = 'delayedgroup'


class DistribcellFilter(Filter):
    filter_type = 'distribcell'


class EnergyFunctionFilter(Filter):
    filter_type = 'energyfunction'

    def __new__(cls, energy=None, y=None, uid=None, new=True, index=None):
        return super().__new__(cls, uid=uid, new=new, index=index)

    def __init__(self, energy=None, y=None, uid=None, new=True, index=None):
        if (energy is None) != (y is None):
            raise AttributeError("Need both energy and y or neither")
        super().__init__(uid, new, index)
        if energy is not None:
            self.set_data(energy, y)

    def set_data(self, energy, y):
        """Set the interpolation information for the filter

        Parameters
        ----------
        energy : numpy.ndarray
            Independent variable for the interpolation
        y : numpy.ndarray
            Dependent variable for the interpolation
        interpolation : {'histogram', 'linear-linear', 'linear-log', 'log-linear', 'log-log', 'quadratic', 'cubic'}
            Interpolation scheme
        """
        energy_array = np.asarray(energy)
        y_array = np.asarray(y)
        energy_p = energy_array.ctypes.data_as(POINTER(c_double))
        y_p = y_array.ctypes.data_as(POINTER(c_double))

        _dll.openmc_energyfunc_filter_set_data(
            self._index, len(energy_array), energy_p, y_p)

    @property
    def energy(self):
        return self._get_attr(_dll.openmc_energyfunc_filter_get_energy)

    @property
    def y(self):
        return self._get_attr(_dll.openmc_energyfunc_filter_get_y)

    @property
    def interpolation(self) -> str:
        interp = c_int()
        _dll.openmc_energyfunc_filter_get_interpolation(self._index, interp)
        return INTERPOLATION_SCHEME[interp.value]

    @interpolation.setter
    def interpolation(self, interp: str):
        interp_ptr = c_char_p(interp.encode())
        _dll.openmc_energyfunc_filter_set_interpolation(self._index, interp_ptr)

    def _get_attr(self, cfunc):
        array_p = POINTER(c_double)()
        n = c_size_t()
        cfunc(self._index, n, array_p)
        return as_array(array_p, (n.value, ))


class LegendreFilter(Filter):
    filter_type = 'legendre'

    def __init__(self, order=None, uid=None, new=True, index=None):
        super().__init__(uid, new, index)
        if order is not None:
            self.order = order

    @property
    def order(self):
        temp_order = c_int()
        _dll.openmc_legendre_filter_get_order(self._index, temp_order)
        return temp_order.value

    @order.setter
    def order(self, order):
        _dll.openmc_legendre_filter_set_order(self._index, order)


class MaterialFilter(Filter):
    filter_type = 'material'

    def __init__(self, bins=None, uid=None, new=True, index=None):
        super().__init__(uid, new, index)
        if bins is not None:
            self.bins = bins

    @property
    def bins(self):
        materials = POINTER(c_int32)()
        n = c_size_t()
        _dll.openmc_material_filter_get_bins(self._index, materials, n)
        return [Material(index=materials[i]) for i in range(n.value)]

    @bins.setter
    def bins(self, materials):
        # Get material indices as int32_t[]
        n = len(materials)
        bins = (c_int32*n)(*(m._index for m in materials))
        _dll.openmc_material_filter_set_bins(self._index, n, bins)


class MaterialFromFilter(Filter):
    filter_type = 'materialfrom'


class MeshFilter(Filter):
    """Mesh filter stored internally.

    This class exposes a Mesh filter that is stored internally in the OpenMC
    library. To obtain a view of a Mesh filter with a given ID, use the
    :data:`openmc.lib.filters` mapping.

    Parameters
    ----------
    mesh : openmc.lib.Mesh
        Mesh to use for the filter
    uid : int or None
        Unique ID of the Mesh filter
    new : bool
        When `index` is None, this argument controls whether a new object is
        created or a view of an existing object is returned.
    index : int
        Index in the `filters` array.

    Attributes
    ----------
    filter_type : str
        Type of filter
    mesh : openmc.lib.Mesh
        Mesh used for the filter
    translation : Iterable of float
        3-D coordinates of the translation vector
    rotation : Iterable of float
        The rotation matrix or angles of the filter mesh. This can either be
        a fully specified 3 x 3 rotation matrix or an Iterable of length 3
        with the angles in degrees about the x, y, and z axes, respectively.

    """
    filter_type = 'mesh'

    def __init__(self, mesh=None, uid=None, new=True, index=None):
        super().__init__(uid, new, index)
        if mesh is not None:
            self.mesh = mesh

    @property
    def mesh(self):
        index_mesh = c_int32()
        _dll.openmc_mesh_filter_get_mesh(self._index, index_mesh)
        return _get_mesh(index_mesh.value)

    @mesh.setter
    def mesh(self, mesh):
        _dll.openmc_mesh_filter_set_mesh(self._index, mesh._index)

    @property
    def translation(self):
        translation = (c_double*3)()
        _dll.openmc_mesh_filter_get_translation(self._index, translation)
        return tuple(translation)

    @translation.setter
    def translation(self, translation):
        _dll.openmc_mesh_filter_set_translation(self._index, (c_double*3)(*translation))

    @property
    def rotation(self):
        rotation_data = np.zeros(12)
        rot_size = c_size_t()

        _dll.openmc_mesh_filter_get_rotation(
            self._index, rotation_data.ctypes.data_as(POINTER(c_double)),
            rot_size)
        rot_size = rot_size.value

        if rot_size == 9:
            return rotation_data[:rot_size].shape(3, 3)
        elif rot_size in (0, 12):
            # If size is 0, rotation_data[9:] will be zeros. This indicates no
            # rotation and is the most straightforward way to always return
            # an iterable of floats
            return rotation_data[9:]
        else:
            raise ValueError(
                f'Invalid size of rotation matrix: {rot_size}')

    @rotation.setter
    def rotation(self, rotation_data):
        flat_rotation = np.asarray(rotation_data, dtype=float).flatten()

        _dll.openmc_mesh_filter_set_rotation(
            self._index, flat_rotation.ctypes.data_as(POINTER(c_double)),
            c_size_t(len(flat_rotation)))

class MeshBornFilter(Filter):
    """MeshBorn filter stored internally.

    This class exposes a MeshBorn filter that is stored internally in the OpenMC
    library. To obtain a view of a MeshBorn filter with a given ID, use the
    :data:`openmc.lib.filters` mapping.

    Parameters
    ----------
    mesh : openmc.lib.Mesh
        Mesh to use for the filter
    uid : int or None
        Unique ID of the MeshBorn filter
    new : bool
        When `index` is None, this argument controls whether a new object is
        created or a view of an existing object is returned.
    index : int
        Index in the `filters` array.

    Attributes
    ----------
    filter_type : str
        Type of filter
    mesh : openmc.lib.Mesh
        Mesh used for the filter
    translation : Iterable of float
        3-D coordinates of the translation vector

    """
    filter_type = 'meshborn'

    def __init__(self, mesh=None, uid=None, new=True, index=None):
        super().__init__(uid, new, index)
        if mesh is not None:
            self.mesh = mesh

    @property
    def mesh(self):
        index_mesh = c_int32()
        _dll.openmc_meshborn_filter_get_mesh(self._index, index_mesh)
        return _get_mesh(index_mesh.value)

    @mesh.setter
    def mesh(self, mesh):
        _dll.openmc_meshborn_filter_set_mesh(self._index, mesh._index)

    @property
    def translation(self):
        translation = (c_double*3)()
        _dll.openmc_meshborn_filter_get_translation(self._index, translation)
        return tuple(translation)

    @translation.setter
    def translation(self, translation):
        _dll.openmc_meshborn_filter_set_translation(self._index, (c_double*3)(*translation))


class MeshMaterialFilter(Filter):
    filter_type = 'meshmaterial'


class MeshSurfaceFilter(Filter):
    """MeshSurface filter stored internally.

    This class exposes a MeshSurface filter that is stored internally in the
    OpenMC library. To obtain a view of a MeshSurface filter with a given ID,
    use the :data:`openmc.lib.filters` mapping.

    Parameters
    ----------
    mesh : openmc.lib.Mesh
        Mesh to use for the filter
    uid : int or None
        Unique ID of the MeshSurface filter
    new : bool
        When `index` is None, this argument controls whether a new object is
        created or a view of an existing object is returned.
    index : int
        Index in the `filters` array.

    Attributes
    ----------
    filter_type : str
        Type of filter
    mesh : openmc.lib.Mesh
        Mesh used for the filter
    translation : Iterable of float
        3-D coordinates of the translation vector

    """
    filter_type = 'meshsurface'

    def __init__(self, mesh=None, uid=None, new=True, index=None):
        super().__init__(uid, new, index)
        if mesh is not None:
            self.mesh = mesh

    @property
    def mesh(self):
        index_mesh = c_int32()
        _dll.openmc_meshsurface_filter_get_mesh(self._index, index_mesh)
        return _get_mesh(index_mesh.value)

    @mesh.setter
    def mesh(self, mesh):
        _dll.openmc_meshsurface_filter_set_mesh(self._index, mesh._index)

    @property
    def translation(self):
        translation = (c_double*3)()
        _dll.openmc_meshsurface_filter_get_translation(self._index, translation)
        return tuple(translation)

    @translation.setter
    def translation(self, translation):
        _dll.openmc_meshsurface_filter_set_translation(self._index, (c_double*3)(*translation))


class MuFilter(Filter):
    filter_type = 'mu'


class MuSurfaceFilter(Filter):
    filter_type = 'musurface'


class ParentNuclideFilter(Filter):
    filter_type = 'parentnuclide'


class ParticleFilter(Filter):
    filter_type = 'particle'

    @property
    def bins(self):
        particle_i = np.zeros((self.n_bins,), dtype=c_int32)
        _dll.openmc_particle_filter_get_bins(
            self._index, particle_i.ctypes.data_as(POINTER(c_int32)))
        return [ParticleType(i) for i in particle_i]


class ParticleProductionFilter(Filter):
    filter_type = 'particleproduction'


class PolarFilter(Filter):
    filter_type = 'polar'


class ReactionFilter(Filter):
    filter_type = 'reaction'


class SphericalHarmonicsFilter(Filter):
    filter_type = 'sphericalharmonics'

    def __init__(self, order=None, uid=None, new=True, index=None):
        super().__init__(uid, new, index)
        if order is not None:
            self.order = order

    @property
    def order(self):
        temp_order = c_int()
        _dll.openmc_sphharm_filter_get_order(self._index, temp_order)
        return temp_order.value

    @order.setter
    def order(self, order):
        _dll.openmc_sphharm_filter_set_order(self._index, order)


def _axis_index(axis):
    """Convert 'x'/'y'/'z' (or 0/1/2) to an integer axis index."""
    if isinstance(axis, str):
        try:
            return {'x': 0, 'y': 1, 'z': 2}[axis.lower()]
        except KeyError:
            raise ValueError(f"Invalid axis '{axis}'; must be 'x', 'y' or 'z'")
    if axis not in (0, 1, 2):
        raise ValueError(f'Invalid axis {axis}; must be 0, 1 or 2')
    return int(axis)


class SpatialBSplineFilter(Filter):
    """Spatial B-spline expansion filter stored internally.

    Parameters
    ----------
    axis : {'x', 'y', 'z'}
        Axis along which the expansion is performed
    knots : iterable of float
        Strictly increasing knot vector (breakpoints)
    degree : int
        Spline degree
    periodic : bool
        Whether the basis is periodic over the knot range
    uid : int or None
        Unique ID of the filter
    new : bool
        When `index` is None, whether a new object is created or a view of an
        existing object is returned.
    index : int
        Index in the `filters` array.

    Attributes
    ----------
    axis : {'x', 'y', 'z'}
    degree : int
    knots : numpy.ndarray
    periodic : bool

    """
    filter_type = 'spatialbspline'

    def __init__(self, axis=None, knots=None, degree=3, periodic=False,
                 uid=None, new=True, index=None):
        super().__init__(uid, new, index)
        if axis is not None:
            self.axis = axis
        if knots is not None:
            self.set_basis(degree, knots, periodic)

    @property
    def axis(self):
        axis = c_int()
        _dll.openmc_spatial_bspline_filter_get_axis(self._index, axis)
        return 'xyz'[axis.value]

    @axis.setter
    def axis(self, axis):
        _dll.openmc_spatial_bspline_filter_set_axis(self._index, _axis_index(axis))

    @property
    def degree(self):
        degree = c_int()
        _dll.openmc_spatial_bspline_filter_get_degree(self._index, degree)
        return degree.value

    @property
    def knots(self):
        knots = POINTER(c_double)()
        n = c_size_t()
        _dll.openmc_spatial_bspline_filter_get_knots(self._index, knots, n)
        return as_array(knots, (n.value,))

    @property
    def periodic(self):
        periodic = c_bool()
        _dll.openmc_spatial_bspline_filter_get_periodic(self._index, periodic)
        return periodic.value

    def set_basis(self, degree, knots, periodic=False):
        """Set the spline degree, knot vector and periodicity."""
        knots = np.ascontiguousarray(knots, dtype=float)
        _dll.openmc_spatial_bspline_filter_set_basis(
            self._index, degree, len(knots),
            knots.ctypes.data_as(POINTER(c_double)), bool(periodic))


class CircumferentialBSplineFilter(Filter):
    """Circumferential B-spline expansion filter stored internally.

    The basis is always periodic over the knot range, which should span 2*pi
    radians.

    Parameters
    ----------
    surface : int or openmc.lib.Surface-like
        Cylinder surface (or its ID)
    knots : iterable of float
        Strictly increasing knot vector in radians
    degree : int
        Spline degree
    uid : int or None
        Unique ID of the filter
    new : bool
        When `index` is None, whether a new object is created or a view of an
        existing object is returned.
    index : int
        Index in the `filters` array.

    Attributes
    ----------
    surface : int
    degree : int
    knots : numpy.ndarray
    periodic : bool
        Always True

    """
    filter_type = 'circumferentialbspline'

    def __init__(self, surface=None, knots=None, degree=3,
                 uid=None, new=True, index=None):
        super().__init__(uid, new, index)
        if surface is not None:
            self.surface = surface
        if knots is not None:
            self.set_basis(degree, knots)

    @property
    def surface(self):
        temp_surface = c_int32()
        _dll.openmc_circumferential_bspline_filter_get_surface(
            self._index, temp_surface)
        return temp_surface.value

    @surface.setter
    def surface(self, surface):
        surface_id = surface if isinstance(surface, int) else surface.id
        _dll.openmc_circumferential_bspline_filter_set_surface(
            self._index, surface_id)

    @property
    def degree(self):
        degree = c_int()
        _dll.openmc_circumferential_bspline_filter_get_degree(self._index, degree)
        return degree.value

    @property
    def knots(self):
        knots = POINTER(c_double)()
        n = c_size_t()
        _dll.openmc_circumferential_bspline_filter_get_knots(self._index, knots, n)
        return as_array(knots, (n.value,))

    @property
    def periodic(self):
        return True

    def set_basis(self, degree, knots):
        """Set the spline degree and knot vector (radians)."""
        knots = np.ascontiguousarray(knots, dtype=float)
        _dll.openmc_circumferential_bspline_filter_set_basis(
            self._index, degree, len(knots),
            knots.ctypes.data_as(POINTER(c_double)))


class CircumferentialChebyshevFilter(Filter):
    """Circumferential Chebyshev expansion filter stored internally.

    Parameters
    ----------
    surface : int or openmc.lib.Surface-like
        Cylinder surface (or its ID)
    order : int
        Expansion order
    uid : int or None
        Unique ID of the filter
    new : bool
        When `index` is None, whether a new object is created or a view of an
        existing object is returned.
    index : int
        Index in the `filters` array.

    """
    filter_type = 'circumferentialchebyshev'

    def __init__(self, surface=None, order=None, uid=None, new=True, index=None):
        super().__init__(uid, new, index)
        if surface is not None:
            self.surface = surface
        if order is not None:
            self.order = order

    @property
    def order(self):
        temp_order = c_int()
        _dll.openmc_circumferential_chebyshev_filter_get_order(self._index, temp_order)
        return temp_order.value

    @order.setter
    def order(self, order):
        _dll.openmc_circumferential_chebyshev_filter_set_order(self._index, order)

    @property
    def surface(self):
        temp_surface = c_int32()
        _dll.openmc_circumferential_chebyshev_filter_get_surface(self._index, temp_surface)
        return temp_surface.value

    @surface.setter
    def surface(self, surface):
        surface_id = surface if isinstance(surface, int) else surface.id
        _dll.openmc_circumferential_chebyshev_filter_set_surface(self._index, surface_id)


class CircumferentialFourierFilter(Filter):
    """Circumferential Fourier expansion filter stored internally.

    Parameters
    ----------
    surface : int or openmc.lib.Surface-like
        Cylinder surface (or its ID)
    order : int
        Expansion order
    uid : int or None
        Unique ID of the filter
    new : bool
        When `index` is None, whether a new object is created or a view of an
        existing object is returned.
    index : int
        Index in the `filters` array.

    """
    filter_type = 'circumferentialfourier'

    def __init__(self, surface=None, order=None, uid=None, new=True, index=None):
        super().__init__(uid, new, index)
        if surface is not None:
            self.surface = surface
        if order is not None:
            self.order = order

    @property
    def order(self):
        temp_order = c_int()
        _dll.openmc_circumferential_fourier_filter_get_order(self._index, temp_order)
        return temp_order.value

    @order.setter
    def order(self, order):
        _dll.openmc_circumferential_fourier_filter_set_order(self._index, order)

    @property
    def surface(self):
        temp_surface = c_int32()
        _dll.openmc_circumferential_fourier_filter_get_surface(self._index, temp_surface)
        return temp_surface.value

    @surface.setter
    def surface(self, surface):
        surface_id = surface if isinstance(surface, int) else surface.id
        _dll.openmc_circumferential_fourier_filter_set_surface(self._index, surface_id)


class CircumferentialLegendreFilter(Filter):
    """Circumferential Legendre expansion filter stored internally.

    Parameters
    ----------
    surface : int or openmc.lib.Surface-like
        Cylinder surface (or its ID)
    order : int
        Expansion order
    uid : int or None
        Unique ID of the filter
    new : bool
        When `index` is None, whether a new object is created or a view of an
        existing object is returned.
    index : int
        Index in the `filters` array.

    """
    filter_type = 'circumferentiallegendre'

    def __init__(self, surface=None, order=None, uid=None, new=True, index=None):
        super().__init__(uid, new, index)
        if surface is not None:
            self.surface = surface
        if order is not None:
            self.order = order

    @property
    def order(self):
        temp_order = c_int()
        _dll.openmc_circumferential_legendre_filter_get_order(self._index, temp_order)
        return temp_order.value

    @order.setter
    def order(self, order):
        _dll.openmc_circumferential_legendre_filter_set_order(self._index, order)

    @property
    def surface(self):
        temp_surface = c_int32()
        _dll.openmc_circumferential_legendre_filter_get_surface(self._index, temp_surface)
        return temp_surface.value

    @surface.setter
    def surface(self, surface):
        surface_id = surface if isinstance(surface, int) else surface.id
        _dll.openmc_circumferential_legendre_filter_set_surface(self._index, surface_id)


class SpatialChebyshevFilter(Filter):
    """Spatial Chebyshev expansion filter stored internally.

    Parameters
    ----------
    order : int
        Expansion order
    uid : int or None
        Unique ID of the filter
    new : bool
        When `index` is None, whether a new object is created or a view of an
        existing object is returned.
    index : int
        Index in the `filters` array.

    Attributes
    ----------
    order : int
        Expansion order
    params : tuple of (int, float, float)
        Axis (0, 1, 2 for x, y, z) and the lower and upper bounds of the
        expansion domain

    """
    filter_type = 'spatialchebyshev'

    def __init__(self, order=None, uid=None, new=True, index=None):
        super().__init__(uid, new, index)
        if order is not None:
            self.order = order

    @property
    def order(self):
        temp_order = c_int()
        _dll.openmc_spatial_chebyshev_filter_get_order(self._index, temp_order)
        return temp_order.value

    @order.setter
    def order(self, order):
        _dll.openmc_spatial_chebyshev_filter_set_order(self._index, order)

    @property
    def params(self):
        axis = c_int()
        lo = c_double()
        hi = c_double()
        _dll.openmc_spatial_chebyshev_filter_get_params(self._index, axis, lo, hi)
        return axis.value, lo.value, hi.value

    @params.setter
    def params(self, params):
        axis, lo, hi = params
        _dll.openmc_spatial_chebyshev_filter_set_params(
            self._index, c_int(_axis_index(axis)), c_double(lo), c_double(hi))


class SpatialFourierFilter(Filter):
    """Spatial Fourier expansion filter stored internally.

    Parameters
    ----------
    order : int
        Expansion order
    uid : int or None
        Unique ID of the filter
    new : bool
        When `index` is None, whether a new object is created or a view of an
        existing object is returned.
    index : int
        Index in the `filters` array.

    Attributes
    ----------
    order : int
        Expansion order
    params : tuple of (int, float, float)
        Axis (0, 1, 2 for x, y, z) and the lower and upper bounds of the
        expansion domain

    """
    filter_type = 'spatialfourier'

    def __init__(self, order=None, uid=None, new=True, index=None):
        super().__init__(uid, new, index)
        if order is not None:
            self.order = order

    @property
    def order(self):
        temp_order = c_int()
        _dll.openmc_spatial_fourier_filter_get_order(self._index, temp_order)
        return temp_order.value

    @order.setter
    def order(self, order):
        _dll.openmc_spatial_fourier_filter_set_order(self._index, order)

    @property
    def params(self):
        axis = c_int()
        lo = c_double()
        hi = c_double()
        _dll.openmc_spatial_fourier_filter_get_params(self._index, axis, lo, hi)
        return axis.value, lo.value, hi.value

    @params.setter
    def params(self, params):
        axis, lo, hi = params
        _dll.openmc_spatial_fourier_filter_set_params(
            self._index, c_int(_axis_index(axis)), c_double(lo), c_double(hi))


class SpatialLegendreFilter(Filter):
    """Spatial Legendre expansion filter stored internally.

    Parameters
    ----------
    order : int
        Expansion order
    uid : int or None
        Unique ID of the filter
    new : bool
        When `index` is None, whether a new object is created or a view of an
        existing object is returned.
    index : int
        Index in the `filters` array.

    Attributes
    ----------
    order : int
        Expansion order
    params : tuple of (int, float, float)
        Axis (0, 1, 2 for x, y, z) and the lower and upper bounds of the
        expansion domain

    """
    filter_type = 'spatiallegendre'

    def __init__(self, order=None, uid=None, new=True, index=None):
        super().__init__(uid, new, index)
        if order is not None:
            self.order = order

    @property
    def order(self):
        temp_order = c_int()
        _dll.openmc_spatial_legendre_filter_get_order(self._index, temp_order)
        return temp_order.value

    @order.setter
    def order(self, order):
        _dll.openmc_spatial_legendre_filter_set_order(self._index, order)

    @property
    def params(self):
        axis = c_int()
        lo = c_double()
        hi = c_double()
        _dll.openmc_spatial_legendre_filter_get_params(self._index, axis, lo, hi)
        return axis.value, lo.value, hi.value

    @params.setter
    def params(self, params):
        axis, lo, hi = params
        _dll.openmc_spatial_legendre_filter_set_params(
            self._index, c_int(_axis_index(axis)), c_double(lo), c_double(hi))


class SurfaceFilter(Filter):
    filter_type = 'surface'


class TimeFilter(Filter):
    filter_type = 'time'


class UniverseFilter(Filter):
    filter_type = 'universe'


class WeightFilter(Filter):
    filter_type = 'weight'


class ZernikeFilter(Filter):
    filter_type = 'zernike'

    def __init__(self, order=None, uid=None, new=True, index=None):
        super().__init__(uid, new, index)
        if order is not None:
            self.order = order

    @property
    def order(self):
        temp_order = c_int()
        _dll.openmc_zernike_filter_get_order(self._index, temp_order)
        return temp_order.value

    @order.setter
    def order(self, order):
        _dll.openmc_zernike_filter_set_order(self._index, order)


class ZernikeRadialFilter(ZernikeFilter):
    filter_type = 'zernikeradial'


_FILTER_TYPE_MAP = {
    'azimuthal': AzimuthalFilter,
    'cell': CellFilter,
    'cellborn': CellbornFilter,
    'cellfrom': CellfromFilter,
    'cellinstance': CellInstanceFilter,
    'collision': CollisionFilter,
    'delayedgroup': DelayedGroupFilter,
    'distribcell': DistribcellFilter,
    'energy': EnergyFilter,
    'energyout': EnergyoutFilter,
    'energyfunction': EnergyFunctionFilter,
    'legendre': LegendreFilter,
    'material': MaterialFilter,
    'materialfrom': MaterialFromFilter,
    'mesh': MeshFilter,
    'meshborn': MeshBornFilter,
    'meshmaterial': MeshMaterialFilter,
    'meshsurface': MeshSurfaceFilter,
    'mu': MuFilter,
    'musurface': MuSurfaceFilter,
    'parentnuclide': ParentNuclideFilter,
    'particle': ParticleFilter,
    'particleproduction': ParticleProductionFilter,
    'polar': PolarFilter,
    'reaction': ReactionFilter,
    'sphericalharmonics': SphericalHarmonicsFilter,
    'spatialbspline': SpatialBSplineFilter,
    'spatialchebyshev': SpatialChebyshevFilter,
    'spatialfourier': SpatialFourierFilter,
    'spatiallegendre': SpatialLegendreFilter,
    'circumferentialbspline': CircumferentialBSplineFilter,
    'circumferentialchebyshev': CircumferentialChebyshevFilter,
    'circumferentialfourier': CircumferentialFourierFilter,
    'circumferentiallegendre': CircumferentialLegendreFilter,
    'surface': SurfaceFilter,
    'time': TimeFilter,
    'universe': UniverseFilter,
    'weight': WeightFilter,
    'zernike': ZernikeFilter,
    'zernikeradial': ZernikeRadialFilter
}


def _get_filter(index):
    filter_type = create_string_buffer(30)
    _dll.openmc_filter_get_type(index, filter_type)
    filter_type = filter_type.value.decode()
    return _FILTER_TYPE_MAP[filter_type](index=index)


class _FilterMapping(Mapping):
    def __getitem__(self, key):
        index = c_int32()
        try:
            _dll.openmc_get_filter_index(key, index)
        except (AllocationError, InvalidIDError) as e:
            # __contains__ expects a KeyError to work correctly
            raise KeyError(str(e))
        return _get_filter(index.value)

    def __iter__(self):
        for i in range(len(self)):
            yield _get_filter(i).id

    def __len__(self):
        return _dll.tally_filters_size()

    def __repr__(self):
        return repr(dict(self))

filters = _FilterMapping()
