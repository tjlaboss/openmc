from numbers import Integral, Real

import lxml.etree as ET
import numpy as np

import openmc
import openmc.checkvalue as cv
from .filter import Filter
from ._xml import get_text
from ._bspline import BSplineBasis


def _fourier_bin_labels(order):
    """Return the bin labels for a Fourier expansion of the given order."""
    bins = ['a0 (constant)'] + [None]*(2*order)
    for i in range(1, order + 1):
        bins[2*i - 1] = f'a{i} (cos)'
        bins[2*i] = f'b{i} (sin)'
    return bins


class _CylinderSurfaceMixin:
    """Mixin providing the validated ``surface`` property for filters that act
    on an axis-aligned cylinder. The surface is stored as its integer ID."""

    @property
    def surface(self):
        return self._surface

    @surface.setter
    def surface(self, surface):
        if isinstance(surface, Integral):
            cv.check_greater_than('surface id', surface, 0, equality=True)
            self._surface = int(surface)
        else:
            cv.check_type('surface', surface,
                          (openmc.XCylinder, openmc.YCylinder, openmc.ZCylinder))
            self._surface = surface.id


class ExpansionFilter(Filter):
    """Abstract filter class for functional expansions."""

    def __init__(self, order, filter_id=None):
        self.order = order
        self.id = filter_id

    def __eq__(self, other):
        if type(self) is not type(other):
            return False
        else:
            return hash(self) == hash(other)

    @property
    def order(self):
        return self._order

    @order.setter
    def order(self, order):
        cv.check_type('expansion order', order, Integral)
        cv.check_greater_than('expansion order', order, 0, equality=True)
        self._order = order

    def to_xml_element(self):
        """Return XML Element representing the filter.

        Returns
        -------
        element : lxml.etree._Element
            XML element containing Legendre filter data

        """
        element = ET.Element('filter')
        element.set('id', str(self.id))
        element.set('type', self.short_name.lower())

        subelement = ET.SubElement(element, 'order')
        subelement.text = str(self.order)

        return element

    @classmethod
    def from_xml_element(cls, elem, **kwargs):
        filter_id = int(get_text(elem, "id"))
        order = int(get_text(elem, "order"))
        return cls(order, filter_id=filter_id)

    def merge(self, other):
        """Merge this filter with another.

        This overrides the behavior of the parent Filter class, since its
        merging technique is to take the union of the set of bins of each
        filter. That technique does not apply to expansion filters, since the
        argument should be the maximum filter order rather than the list of all
        bins.

        Parameters
        ----------
        other : openmc.Filter
            Filter to merge with

        Returns
        -------
        merged_filter : openmc.Filter
            Filter resulting from the merge

        """

        if not self.can_merge(other):
            msg = f'Unable to merge "{type(self)}" with "{type(other)}"'
            raise ValueError(msg)

        # Create a new filter with these bins and a new auto-generated ID
        return type(self)(max(self.order, other.order))


class LegendreFilter(ExpansionFilter):
    r"""Score Legendre expansion moments up to specified order.

    This filter allows scores to be multiplied by Legendre polynomials of the
    change in particle angle (:math:`\mu`) up to a user-specified order.

    Parameters
    ----------
    order : int
        Maximum Legendre polynomial order
    filter_id : int or None
        Unique identifier for the filter

    Attributes
    ----------
    order : int
        Maximum Legendre polynomial order
    id : int
        Unique identifier for the filter
    num_bins : int
        The number of filter bins

    """

    def __hash__(self):
        string = type(self).__name__ + '\n'
        string += '{: <16}=\t{}\n'.format('\tOrder', self.order)
        return hash(string)

    def __repr__(self):
        string = type(self).__name__ + '\n'
        string += '{: <16}=\t{}\n'.format('\tOrder', self.order)
        string += '{: <16}=\t{}\n'.format('\tID', self.id)
        return string

    @ExpansionFilter.order.setter
    def order(self, order):
        ExpansionFilter.order.__set__(self, order)
        self.bins = [f'P{i}' for i in range(order + 1)]

    @classmethod
    def from_hdf5(cls, group, **kwargs):
        if group['type'][()].decode() != cls.short_name.lower():
            raise ValueError("Expected HDF5 data for filter type '"
                             + cls.short_name.lower() + "' but got '"
                             + group['type'][()].decode() + " instead")

        filter_id = int(group.name.split('/')[-1].lstrip('filter '))

        out = cls(group['order'][()], filter_id)

        return out


class SpatialExpansionFilter(ExpansionFilter):
    """Abstract base class for spatial functional expansion filters.

    This class provides common functionality for filters that expand
    tally data along a spatial axis (x, y, or z) within a bounded region.
    Subclasses must implement the order setter to define their specific
    bin structure.

    Parameters
    ----------
    order : int
        Maximum expansion order
    axis : {'x', 'y', 'z'}
        Axis along which to take the expansion
    minimum : float
        Minimum value along selected axis
    maximum : float
        Maximum value along selected axis
    filter_id : int or None
        Unique identifier for the filter

    Attributes
    ----------
    order : int
        Maximum expansion order
    axis : {'x', 'y', 'z'}
        Axis along which to take the expansion
    minimum : float
        Minimum value along selected axis
    maximum : float
        Maximum value along selected axis
    id : int
        Unique identifier for the filter
    num_bins : int
        The number of filter bins

    """

    def __init__(self, order, axis, minimum, maximum, filter_id=None):
        super().__init__(order, filter_id)
        self.axis = axis
        self.minimum = minimum
        self.maximum = maximum

    def __hash__(self):
        string = type(self).__name__ + '\n'
        string += '{: <16}=\t{}\n'.format('\tOrder', self.order)
        string += '{: <16}=\t{}\n'.format('\tAxis', self.axis)
        string += '{: <16}=\t{}\n'.format('\tMin', self.minimum)
        string += '{: <16}=\t{}\n'.format('\tMax', self.maximum)
        return hash(string)

    def __repr__(self):
        string = type(self).__name__ + '\n'
        string += '{: <16}=\t{}\n'.format('\tOrder', self.order)
        string += '{: <16}=\t{}\n'.format('\tAxis', self.axis)
        string += '{: <16}=\t{}\n'.format('\tMin', self.minimum)
        string += '{: <16}=\t{}\n'.format('\tMax', self.maximum)
        string += '{: <16}=\t{}\n'.format('\tID', self.id)
        return string

    @property
    def axis(self):
        return self._axis

    @axis.setter
    def axis(self, axis):
        cv.check_value('axis', axis, ('x', 'y', 'z'))
        self._axis = axis

    @property
    def minimum(self):
        return self._minimum

    @minimum.setter
    def minimum(self, minimum):
        cv.check_type('minimum', minimum, Real)
        self._minimum = minimum

    @property
    def maximum(self):
        return self._maximum

    @maximum.setter
    def maximum(self, maximum):
        cv.check_type('maximum', maximum, Real)
        self._maximum = maximum

    def to_xml_element(self):
        """Return XML Element representing the filter.

        Returns
        -------
        element : lxml.etree._Element
            XML element containing spatial expansion filter data

        """
        element = super().to_xml_element()
        subelement = ET.SubElement(element, 'axis')
        subelement.text = self.axis
        subelement = ET.SubElement(element, 'min')
        subelement.text = str(self.minimum)
        subelement = ET.SubElement(element, 'max')
        subelement.text = str(self.maximum)
        return element

    def can_merge(self, other):
        return (super().can_merge(other) and self.axis == other.axis and
                self.minimum == other.minimum and
                self.maximum == other.maximum)

    def merge(self, other):
        if not self.can_merge(other):
            msg = f'Unable to merge "{type(self)}" with "{type(other)}"'
            raise ValueError(msg)
        return type(self)(max(self.order, other.order), self.axis,
                          self.minimum, self.maximum)

    @classmethod
    def from_xml_element(cls, elem, **kwargs):
        filter_id = int(get_text(elem, "id"))
        order = int(get_text(elem, "order"))
        axis = get_text(elem, "axis")
        minimum = float(get_text(elem, "min"))
        maximum = float(get_text(elem, "max"))
        return cls(order, axis, minimum, maximum, filter_id=filter_id)

    @classmethod
    def from_hdf5(cls, group, **kwargs):
        if group['type'][()].decode() != cls.short_name.lower():
            raise ValueError("Expected HDF5 data for filter type '"
                             + cls.short_name.lower() + "' but got '"
                             + group['type'][()].decode() + " instead")

        filter_id = int(group.name.split('/')[-1].lstrip('filter '))
        order = group['order'][()]
        axis = group['axis'][()].decode()
        min_, max_ = group['min'][()], group['max'][()]

        return cls(order, axis, min_, max_, filter_id)


class SpatialChebyshevFilter(SpatialExpansionFilter):
    r"""Score Chebyshev expansion moments in space up to specified order.

    This filter allows scores to be multiplied by Chebyshev polynomials
    (first kind) of the particle's position along a particular axis,
    normalized to a given range, up to a user-specified order.

    Parameters
    ----------
    order : int
        Maximum Chebyshev polynomial order
    axis : {'x', 'y', 'z'}
        Axis along which to take the expansion
    minimum : float
        Minimum value along selected axis
    maximum : float
        Maximum value along selected axis
    filter_id : int or None
        Unique identifier for the filter

    Attributes
    ----------
    order : int
        Maximum Chebyshev polynomial order
    axis : {'x', 'y', 'z'}
        Axis along which to take the expansion
    minimum : float
        Minimum value along selected axis
    maximum : float
        Maximum value along selected axis
    id : int
        Unique identifier for the filter
    num_bins : int
        The number of filter bins

    """

    @ExpansionFilter.order.setter
    def order(self, order):
        ExpansionFilter.order.__set__(self, order)
        self.bins = [f'T{i}' for i in range(order + 1)]


class SpatialFourierFilter(SpatialExpansionFilter):
    r"""Score Fourier expansion moments in space up to specified order.

    This filter allows scores to be multiplied by Fourier basis functions of
    the particle's position along a particular axis, normalized to a given
    range, up to a user-specified order.

    Parameters
    ----------
    order : int
        Maximum Fourier expansion order
    axis : {'x', 'y', 'z'}
        Axis along which to take the expansion
    minimum : float
        Minimum value along selected axis
    maximum : float
        Maximum value along selected axis
    filter_id : int or None
        Unique identifier for the filter

    Attributes
    ----------
    order : int
        Maximum Fourier expansion order
    axis : {'x', 'y', 'z'}
        Axis along which to take the expansion
    minimum : float
        Minimum value along selected axis
    maximum : float
        Maximum value along selected axis
    id : int
        Unique identifier for the filter
    num_bins : int
        The number of filter bins (2*order + 1)

    """

    @ExpansionFilter.order.setter
    def order(self, order):
        ExpansionFilter.order.__set__(self, order)
        self.bins = _fourier_bin_labels(order)


class SpatialLegendreFilter(SpatialExpansionFilter):
    r"""Score Legendre expansion moments in space up to specified order.

    This filter allows scores to be multiplied by Legendre polynomials of the
    the particle's position along a particular axis, normalized to a given
    range, up to a user-specified order.

    Parameters
    ----------
    order : int
        Maximum Legendre polynomial order
    axis : {'x', 'y', 'z'}
        Axis along which to take the expansion
    minimum : float
        Minimum value along selected axis
    maximum : float
        Maximum value along selected axis
    filter_id : int or None
        Unique identifier for the filter

    Attributes
    ----------
    order : int
        Maximum Legendre polynomial order
    axis : {'x', 'y', 'z'}
        Axis along which to take the expansion
    minimum : float
        Minimum value along selected axis
    maximum : float
        Maximum value along selected axis
    id : int
        Unique identifier for the filter
    num_bins : int
        The number of filter bins

    """

    @ExpansionFilter.order.setter
    def order(self, order):
        ExpansionFilter.order.__set__(self, order)
        self.bins = [f'P{i}' for i in range(order + 1)]


class SphericalHarmonicsFilter(ExpansionFilter):
    r"""Score spherical harmonic expansion moments up to specified order.

    This filter allows you to obtain real spherical harmonic moments of either
    the particle's direction or the cosine of the scattering angle. Specifying
    a filter with order :math:`\ell` tallies moments for all orders from 0 to
    :math:`\ell`.

    Parameters
    ----------
    order : int
        Maximum spherical harmonics order, :math:`\ell`
    filter_id : int or None
        Unique identifier for the filter

    Attributes
    ----------
    order : int
        Maximum spherical harmonics order, :math:`\ell`
    id : int
        Unique identifier for the filter
    cosine : {'scatter', 'particle'}
        How to handle the cosine term.
    num_bins : int
        The number of filter bins

    """

    def __init__(self, order, filter_id=None):
        super().__init__(order, filter_id)
        self._cosine = 'particle'

    def __hash__(self):
        string = type(self).__name__ + '\n'
        string += '{: <16}=\t{}\n'.format('\tOrder', self.order)
        string += '{: <16}=\t{}\n'.format('\tCosine', self.cosine)
        return hash(string)

    def __repr__(self):
        string = type(self).__name__ + '\n'
        string += '{: <16}=\t{}\n'.format('\tOrder', self.order)
        string += '{: <16}=\t{}\n'.format('\tCosine', self.cosine)
        string += '{: <16}=\t{}\n'.format('\tID', self.id)
        return string

    @ExpansionFilter.order.setter
    def order(self, order):
        ExpansionFilter.order.__set__(self, order)
        self.bins = [f'Y{n},{m}'
                     for n in range(order + 1)
                     for m in range(-n, n + 1)]

    @property
    def cosine(self):
        return self._cosine

    @cosine.setter
    def cosine(self, cosine):
        cv.check_value('Spherical harmonics cosine treatment', cosine,
                       ('scatter', 'particle'))
        self._cosine = cosine

    @classmethod
    def from_hdf5(cls, group, **kwargs):
        if group['type'][()].decode() != cls.short_name.lower():
            raise ValueError("Expected HDF5 data for filter type '"
                             + cls.short_name.lower() + "' but got '"
                             + group['type'][()].decode() + " instead")

        filter_id = int(group.name.split('/')[-1].lstrip('filter '))

        out = cls(group['order'][()], filter_id)
        out.cosine = group['cosine'][()].decode()

        return out

    def to_xml_element(self):
        """Return XML Element representing the filter.

        Returns
        -------
        element : lxml.etree._Element
            XML element containing spherical harmonics filter data

        """
        element = super().to_xml_element()
        element.set('cosine', self.cosine)
        return element

    @classmethod
    def from_xml_element(cls, elem, **kwargs):
        filter_id = int(get_text(elem, "id"))
        order = int(get_text(elem, "order"))
        filter = cls(order, filter_id=filter_id)
        filter.cosine = get_text(elem, "cosine")
        return filter


class ZernikeFilter(ExpansionFilter):
    r"""Score Zernike expansion moments in space up to specified order.

    This filter allows scores to be multiplied by Zernike polynomials of the
    particle's position normalized to a given unit circle, up to a
    user-specified order. The standard Zernike polynomials follow the
    definition by Born and Wolf, *Principles of Optics* and are defined as

    .. math::
        Z_n^m(\rho, \theta) = R_n^m(\rho) \cos (m\theta), \quad m > 0

        Z_n^{m}(\rho, \theta) = R_n^{m}(\rho) \sin (m\theta), \quad m < 0

        Z_n^{m}(\rho, \theta) = R_n^{m}(\rho), \quad m = 0

    where the radial polynomials are

    .. math::
        R_n^m(\rho) = \sum\limits_{k=0}^{(n-m)/2} \frac{(-1)^k (n-k)!}{k! (
        \frac{n+m}{2} - k)! (\frac{n-m}{2} - k)!} \rho^{n-2k}.

    With this definition, the integral of :math:`(Z_n^m)^2` over the unit disk
    is :math:`\frac{\epsilon_m\pi}{2n+2}` for each polynomial where
    :math:`\epsilon_m` is 2 if :math:`m` equals 0 and 1 otherwise.

    Specifying a filter with order N tallies moments for all :math:`n` from 0
    to N and each value of :math:`m`. The ordering of the Zernike polynomial
    moments follows the ANSI Z80.28 standard, where the one-dimensional index
    :math:`j` corresponds to the :math:`n` and :math:`m` by

    .. math::
        j = \frac{n(n + 2) + m}{2}.

    Parameters
    ----------
    order : int
        Maximum Zernike polynomial order
    x : float
        x-coordinate of center of circle for normalization
    y : float
        y-coordinate of center of circle for normalization
    r : float
        Radius of circle for normalization

    Attributes
    ----------
    order : int
        Maximum Zernike polynomial order
    x : float
        x-coordinate of center of circle for normalization
    y : float
        y-coordinate of center of circle for normalization
    r : float
        Radius of circle for normalization
    id : int
        Unique identifier for the filter
    num_bins : int
        The number of filter bins

    """

    def __init__(self, order, x=0.0, y=0.0, r=1.0, filter_id=None):
        super().__init__(order, filter_id)
        self.x = x
        self.y = y
        self.r = r

    def __hash__(self):
        string = type(self).__name__ + '\n'
        string += '{: <16}=\t{}\n'.format('\tOrder', self.order)
        string += '{: <16}=\t{}\n'.format('\tX', self.x)
        string += '{: <16}=\t{}\n'.format('\tY', self.y)
        string += '{: <16}=\t{}\n'.format('\tR', self.r)
        return hash(string)

    def __repr__(self):
        string = type(self).__name__ + '\n'
        string += '{: <16}=\t{}\n'.format('\tOrder', self.order)
        string += '{: <16}=\t{}\n'.format('\tID', self.id)
        return string

    @ExpansionFilter.order.setter
    def order(self, order):
        ExpansionFilter.order.__set__(self, order)
        self.bins = [f'Z{n},{m}'
                     for n in range(order + 1)
                     for m in range(-n, n + 1, 2)]

    @property
    def x(self):
        return self._x

    @x.setter
    def x(self, x):
        cv.check_type('x', x, Real)
        self._x = x

    @property
    def y(self):
        return self._y

    @y.setter
    def y(self, y):
        cv.check_type('y', y, Real)
        self._y = y

    @property
    def r(self):
        return self._r

    @r.setter
    def r(self, r):
        cv.check_type('r', r, Real)
        self._r = r

    @classmethod
    def from_hdf5(cls, group, **kwargs):
        if group['type'][()].decode() != cls.short_name.lower():
            raise ValueError("Expected HDF5 data for filter type '"
                             + cls.short_name.lower() + "' but got '"
                             + group['type'][()].decode() + " instead")

        filter_id = int(group.name.split('/')[-1].lstrip('filter '))
        order = group['order'][()]
        x, y, r = group['x'][()], group['y'][()], group['r'][()]

        return cls(order, x, y, r, filter_id)

    def to_xml_element(self):
        """Return XML Element representing the filter.

        Returns
        -------
        element : lxml.etree._Element
            XML element containing Zernike filter data

        """
        element = super().to_xml_element()
        subelement = ET.SubElement(element, 'x')
        subelement.text = str(self.x)
        subelement = ET.SubElement(element, 'y')
        subelement.text = str(self.y)
        subelement = ET.SubElement(element, 'r')
        subelement.text = str(self.r)

        return element

    @classmethod
    def from_xml_element(cls, elem, **kwargs):
        filter_id = int(get_text(elem, "id"))
        order = int(get_text(elem, "order"))
        x = float(get_text(elem, "x"))
        y = float(get_text(elem, "y"))
        r = float(get_text(elem, "r"))
        return cls(order, x, y, r, filter_id=filter_id)


class ZernikeRadialFilter(ZernikeFilter):
    r"""Score the :math:`m = 0` (radial variation only) Zernike moments up to
    specified order.

    The Zernike polynomials are defined the same as in :class:`ZernikeFilter`.

    .. math::

        Z_n^{0}(\rho, \theta) = R_n^{0}(\rho)

    where the radial polynomials are

    .. math::
        R_n^{0}(\rho) = \sum\limits_{k=0}^{n/2} \frac{(-1)^k (n-k)!}{k! ((
        \frac{n}{2} - k)!)^{2}} \rho^{n-2k}.

    With this definition, the integral of :math:`(Z_n^0)^2` over the unit disk
    is :math:`\frac{\pi}{n+1}`.

    If there is only radial dependency, the polynomials are integrated over
    the azimuthal angles. The only terms left are :math:`Z_n^{0}(\rho, \theta)
    = R_n^{0}(\rho)`. Note that :math:`n` could only be even orders.
    Therefore, for a radial Zernike polynomials up to order of :math:`n`,
    there are :math:`\frac{n}{2} + 1` terms in total. The indexing is from the
    lowest even order (0) to highest even order.

    Parameters
    ----------
    order : int
        Maximum radial Zernike polynomial order
    x : float
        x-coordinate of center of circle for normalization
    y : float
        y-coordinate of center of circle for normalization
    r : float
        Radius of circle for normalization

    Attributes
    ----------
    order : int
        Maximum radial Zernike polynomial order
    x : float
        x-coordinate of center of circle for normalization
    y : float
        y-coordinate of center of circle for normalization
    r : float
        Radius of circle for normalization
    id : int
        Unique identifier for the filter
    num_bins : int
        The number of filter bins

    """

    @ExpansionFilter.order.setter
    def order(self, order):
        ExpansionFilter.order.__set__(self, order)
        self.bins = [f'Z{n},0' for n in range(0, order+1, 2)]


class CircumferentialExpansionFilter(_CylinderSurfaceMixin, ExpansionFilter):
    """Abstract base class for circumferential functional expansion filters.

    This class provides common functionality for filters that expand tally
    data about the circumference of an axis-aligned cylinder. Subclasses must
    implement the order setter to define their specific bin structure.

    Parameters
    ----------
    surface : openmc.XCylinder, openmc.YCylinder, openmc.ZCylinder, or int
        The cylinder about which to take the expansion, or its ID
    order : int
        Maximum expansion order
    filter_id : int or None
        Unique identifier for the filter

    Attributes
    ----------
    surface : int
        ID of the cylinder about which the expansion is taken
    order : int
        Maximum expansion order
    id : int
        Unique identifier for the filter
    num_bins : int
        The number of filter bins

    """

    def __init__(self, surface, order, filter_id=None):
        super().__init__(order, filter_id)
        self.surface = surface

    def __hash__(self):
        string = type(self).__name__ + '\n'
        string += '{: <16}=\t{}\n'.format('\tOrder', self.order)
        string += '{: <16}=\t{}\n'.format('\tSurface', self.surface)
        return hash(string)

    def __repr__(self):
        string = type(self).__name__ + '\n'
        string += '{: <16}=\t{}\n'.format('\tOrder', self.order)
        string += '{: <16}=\t{}\n'.format('\tSurface', self.surface)
        string += '{: <16}=\t{}\n'.format('\tID', self.id)
        return string

    def can_merge(self, other):
        return super().can_merge(other) and self.surface == other.surface

    def merge(self, other):
        if not self.can_merge(other):
            msg = f'Unable to merge "{type(self)}" with "{type(other)}"'
            raise ValueError(msg)
        return type(self)(self.surface, max(self.order, other.order))

    def to_xml_element(self):
        element = super().to_xml_element()
        subelement = ET.SubElement(element, 'surface')
        subelement.text = str(self.surface)
        return element

    @classmethod
    def from_xml_element(cls, elem, **kwargs):
        filter_id = int(get_text(elem, "id"))
        order = int(get_text(elem, "order"))
        surface = int(get_text(elem, "surface"))
        return cls(surface, order, filter_id=filter_id)

    @classmethod
    def from_hdf5(cls, group, **kwargs):
        if group['type'][()].decode() != cls.short_name.lower():
            raise ValueError("Expected HDF5 data for filter type '"
                             + cls.short_name.lower() + "' but got '"
                             + group['type'][()].decode() + " instead")

        filter_id = int(group.name.split('/')[-1].lstrip('filter '))
        order = group['order'][()]
        surface = int(group['surface'][()])
        return cls(surface, order, filter_id)


class CircumferentialChebyshevFilter(CircumferentialExpansionFilter):
    r"""Score Chebyshev expansion moments about a cylinder's circumference.

    This filter allows scores to be multiplied by Chebyshev polynomials
    (first kind) of a particle's azimuthal position about an axis-aligned
    cylinder, up to a user-specified order. Only used in conjunction with a
    current score on the same surface.

    Parameters
    ----------
    surface : openmc.XCylinder, openmc.YCylinder, openmc.ZCylinder, or int
        The cylinder about which to take the expansion, or its ID
    order : int
        Maximum Chebyshev polynomial order
    filter_id : int or None
        Unique identifier for the filter

    Attributes
    ----------
    surface : int
        ID of the cylinder about which the expansion is taken
    order : int
        Maximum Chebyshev polynomial order
    id : int
        Unique identifier for the filter
    num_bins : int
        The number of filter bins

    """

    @ExpansionFilter.order.setter
    def order(self, order):
        ExpansionFilter.order.__set__(self, order)
        self.bins = [f'T{i}' for i in range(order + 1)]


class CircumferentialFourierFilter(CircumferentialExpansionFilter):
    r"""Score Fourier expansion moments about a cylinder's circumference.

    This filter allows scores to be multiplied by Fourier basis functions of a
    particle's azimuthal position about an axis-aligned cylinder, up to a
    user-specified order. Only used in conjunction with a current score on the
    same surface.

    Parameters
    ----------
    surface : openmc.XCylinder, openmc.YCylinder, openmc.ZCylinder, or int
        The cylinder about which to take the expansion, or its ID
    order : int
        Maximum Fourier expansion order
    filter_id : int or None
        Unique identifier for the filter

    Attributes
    ----------
    surface : int
        ID of the cylinder about which the expansion is taken
    order : int
        Maximum Fourier expansion order
    id : int
        Unique identifier for the filter
    num_bins : int
        The number of filter bins (2*order + 1)

    """

    @ExpansionFilter.order.setter
    def order(self, order):
        ExpansionFilter.order.__set__(self, order)
        self.bins = _fourier_bin_labels(order)


class CircumferentialLegendreFilter(CircumferentialExpansionFilter):
    r"""Score Legendre expansion moments about a cylinder's circumference.

    This filter allows scores to be multiplied by Legendre polynomials of a
    particle's azimuthal position about an axis-aligned cylinder, up to a
    user-specified order. Only used in conjunction with a current score on the
    same surface.

    Parameters
    ----------
    surface : openmc.XCylinder, openmc.YCylinder, openmc.ZCylinder, or int
        The cylinder about which to take the expansion, or its ID
    order : int
        Maximum Legendre polynomial order
    filter_id : int or None
        Unique identifier for the filter

    Attributes
    ----------
    surface : int
        ID of the cylinder about which the expansion is taken
    order : int
        Maximum Legendre polynomial order
    id : int
        Unique identifier for the filter
    num_bins : int
        The number of filter bins

    """

    @ExpansionFilter.order.setter
    def order(self, order):
        ExpansionFilter.order.__set__(self, order)
        self.bins = [f'P{i}' for i in range(order + 1)]


class _BSplineFilter(Filter):
    r"""Abstract base class for B-spline tally filters.

    A B-spline filter scores each event into the basis functions
    :math:`B_i(x)` of a spline space defined by a degree, a set of
    breakpoints (knots) and a periodicity flag. The tallied value for bin
    :math:`i` is the moment :math:`m_i = \sum_k w_k B_i(x_k)` where :math:`w_k`
    is the event score. These moments are *not* orthogonal projections:
    the basis is not orthogonal, so the coefficients :math:`c_j` of the
    expansion :math:`f(x) = \sum_j c_j B_j(x)` must be obtained by solving
    :math:`G c = m` with the Gram matrix :math:`G_{ij} = \int B_i B_j dx`.
    Use :meth:`reconstruct` for this.

    """

    def __init__(self, knots, degree, periodic, filter_id=None):
        self._knots = None
        self._degree = None
        self._periodic = False
        self._basis = None
        self.degree = degree
        self._periodic = periodic
        self.knots = knots
        self.id = filter_id

    def __eq__(self, other):
        if type(self) is not type(other):
            return False
        return hash(self) == hash(other)

    def _param_string(self):
        string = '{: <16}=\t{}\n'.format('\tDegree', self.degree)
        string += '{: <16}=\t{}\n'.format('\tKnots', self.knots.tolist())
        string += '{: <16}=\t{}\n'.format('\tPeriodic', self.periodic)
        return string

    def _rebuild(self):
        if self._knots is None or self._degree is None:
            return
        self._basis = BSplineBasis(self._degree, self._knots, self._periodic)
        self.bins = [f'B{i}' for i in range(self._basis.n_basis)]

    @property
    def degree(self):
        return self._degree

    @degree.setter
    def degree(self, degree):
        cv.check_type('B-spline degree', degree, Integral)
        cv.check_greater_than('B-spline degree', degree, 0, equality=True)
        old = self._degree
        self._degree = int(degree)
        try:
            self._rebuild()
        except Exception:
            self._degree = old
            raise

    @property
    def knots(self):
        return self._knots.copy()

    @knots.setter
    def knots(self, knots):
        cv.check_iterable_type('B-spline knots', knots, Real)
        arr = np.array(knots, dtype=float)
        if arr.size < 2:
            raise ValueError('B-spline knots must contain at least two values')
        if np.any(np.diff(arr) <= 0.0):
            raise ValueError('B-spline knots must be strictly increasing')
        old = self._knots
        self._knots = arr
        try:
            self._rebuild()
        except Exception:
            self._knots = old
            raise

    @property
    def periodic(self):
        return self._periodic

    @periodic.setter
    def periodic(self, periodic):
        cv.check_type('periodic', periodic, bool)
        old = self._periodic
        self._periodic = periodic
        try:
            self._rebuild()
        except Exception:
            self._periodic = old
            raise

    @property
    def basis(self):
        """:class:`openmc._bspline.BSplineBasis` describing the filter."""
        return self._basis

    @property
    def num_bins(self):
        return self._basis.n_basis

    def gram_matrix(self):
        r"""Return the Gram matrix :math:`G_{ij} = \int B_i B_j dx`.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(num_bins, num_bins)``

        """
        return self._basis.gram_matrix()

    def reconstruct(self, moments):
        r"""Convert tallied moments into spline coefficients.

        Solves :math:`G c = m`, where :math:`m_i = \sum w B_i(x)` are the
        tallied moments.

        Parameters
        ----------
        moments : array_like
            Moments of shape ``(num_bins,)`` or ``(num_bins, k)``

        Returns
        -------
        numpy.ndarray
            Coefficients with the same shape as ``moments``

        """
        return self._basis.reconstruct(moments)

    def evaluate(self, coefficients, x):
        r"""Evaluate :math:`f(x) = \sum_i c_i B_i(x)`.

        Parameters
        ----------
        coefficients : array_like
            Coefficients of shape ``(num_bins,)`` or ``(num_bins, k)``
        x : float or array_like
            Evaluation points

        Returns
        -------
        numpy.ndarray
            Values of shape ``(len(x),)`` or ``(len(x), k)``

        """
        return self._basis.evaluate(coefficients, x)

    def _base_xml_element(self):
        element = ET.Element('filter')
        element.set('id', str(self.id))
        element.set('type', self.short_name.lower())
        return element

    def _add_bspline_xml(self, element):
        sub = ET.SubElement(element, 'degree')
        sub.text = str(self.degree)
        sub = ET.SubElement(element, 'knots')
        sub.text = ' '.join(repr(float(k)) for k in self._knots)

    @staticmethod
    def _check_hdf5_type(cls, group):
        found = group['type'][()].decode()
        if found != cls.short_name.lower():
            raise ValueError("Expected HDF5 data for filter type '"
                             + cls.short_name.lower() + "' but got '"
                             + found + "' instead")

    @staticmethod
    def _hdf5_id(group):
        return int(group.name.split('/')[-1].lstrip('filter '))


class SpatialBSplineFilter(_BSplineFilter):
    r"""Score B-spline basis moments along a spatial axis.

    Each event with position :math:`x` along the chosen axis contributes its
    score multiplied by every B-spline basis function :math:`B_i(x)`. Events
    are scored only if the position lies in :math:`[t_0, t_m]`, even for a
    periodic basis. The tallied bin values are moments
    :math:`m_i = \sum_k w_k B_i(x_k)`. Because the basis is not orthogonal,
    these are not projection coefficients; the coefficients :math:`c_j` of
    :math:`f(x) = \sum_j c_j B_j(x)` satisfy :math:`G c = m` with
    :math:`G_{ij} = \int B_i B_j dx`, which :meth:`reconstruct` solves.

    The breakpoints :math:`t_0 < \dots < t_m` define :math:`m` intervals.
    A clamped basis has :math:`m + p` functions for degree :math:`p`; a
    periodic basis has :math:`m` functions and requires :math:`m \ge p + 1`.

    Parameters
    ----------
    axis : {'x', 'y', 'z'}
        Axis along which to take the expansion
    knots : iterable of float
        Strictly increasing breakpoints, at least two
    degree : int
        Spline degree
    periodic : bool
        Whether the basis is periodic over the knot span
    filter_id : int or None
        Unique identifier for the filter

    Attributes
    ----------
    axis : {'x', 'y', 'z'}
    knots : numpy.ndarray
    degree : int
    periodic : bool
    minimum : float
        First knot (read-only)
    maximum : float
        Last knot (read-only)
    basis : openmc._bspline.BSplineBasis
    bins : list of str
    id : int
    num_bins : int
        The number of basis functions

    """

    def __init__(self, axis, knots, degree=3, periodic=False, filter_id=None):
        self.axis = axis
        cv.check_type('periodic', periodic, bool)
        super().__init__(knots, degree, periodic, filter_id)

    @classmethod
    def uniform(cls, axis, minimum, maximum, num_intervals, degree=3,
                periodic=False, filter_id=None):
        """Create a filter with uniformly spaced knots.

        Parameters
        ----------
        axis : {'x', 'y', 'z'}
            Axis along which to take the expansion
        minimum, maximum : float
            Bounds of the region
        num_intervals : int
            Number of knot intervals
        degree : int
            Spline degree
        periodic : bool
            Whether the basis is periodic
        filter_id : int or None
            Unique identifier for the filter

        Returns
        -------
        SpatialBSplineFilter

        """
        cv.check_type('minimum', minimum, Real)
        cv.check_type('maximum', maximum, Real)
        cv.check_type('num_intervals', num_intervals, Integral)
        cv.check_greater_than('num_intervals', num_intervals, 0)
        knots = np.linspace(minimum, maximum, num_intervals + 1)
        return cls(axis, knots, degree, periodic, filter_id)

    def __hash__(self):
        string = type(self).__name__ + '\n'
        string += '{: <16}=\t{}\n'.format('\tAxis', self.axis)
        string += self._param_string()
        return hash(string)

    def __repr__(self):
        string = type(self).__name__ + '\n'
        string += '{: <16}=\t{}\n'.format('\tAxis', self.axis)
        string += self._param_string()
        string += '{: <16}=\t{}\n'.format('\tID', self.id)
        return string

    @property
    def axis(self):
        return self._axis

    @axis.setter
    def axis(self, axis):
        cv.check_value('axis', axis, ('x', 'y', 'z'))
        self._axis = axis

    @property
    def minimum(self):
        return float(self._knots[0])

    @property
    def maximum(self):
        return float(self._knots[-1])

    def can_merge(self, other):
        return (super().can_merge(other) and self.axis == other.axis and
                self.degree == other.degree and
                self.periodic == other.periodic and
                np.array_equal(self._knots, other._knots))

    def merge(self, other):
        if not self.can_merge(other):
            msg = f'Unable to merge "{type(self)}" with "{type(other)}"'
            raise ValueError(msg)
        return type(self)(self.axis, self.knots, self.degree, self.periodic)

    def to_xml_element(self):
        """Return XML Element representing the filter.

        Returns
        -------
        element : lxml.etree._Element
            XML element containing spatial B-spline filter data

        """
        element = self._base_xml_element()
        sub = ET.SubElement(element, 'axis')
        sub.text = self.axis
        self._add_bspline_xml(element)
        sub = ET.SubElement(element, 'periodic')
        sub.text = 'true' if self.periodic else 'false'
        return element

    @classmethod
    def from_xml_element(cls, elem, **kwargs):
        filter_id = int(get_text(elem, "id"))
        axis = get_text(elem, "axis")
        degree = int(get_text(elem, "degree"))
        knots = [float(x) for x in get_text(elem, "knots").split()]
        periodic = get_text(elem, "periodic", "false").strip().lower() in (
            'true', '1')
        return cls(axis, knots, degree, periodic, filter_id=filter_id)

    @classmethod
    def from_hdf5(cls, group, **kwargs):
        cls._check_hdf5_type(cls, group)
        filter_id = cls._hdf5_id(group)
        axis = group['axis'][()].decode()
        degree = int(group['degree'][()])
        knots = np.asarray(group['knots'][()], dtype=float)
        periodic = bool(group['periodic'][()])
        return cls(axis, knots, degree, periodic, filter_id)


class CircumferentialBSplineFilter(_CylinderSurfaceMixin, _BSplineFilter):
    r"""Score periodic B-spline basis moments about a cylinder's circumference.

    Each event with azimuthal angle :math:`\theta` about an axis-aligned
    cylinder contributes its score multiplied by every periodic B-spline
    basis function :math:`B_i(\theta)`. This filter is meant to be used with
    ``current`` scores on the same surface. The tallied moments
    :math:`m_i = \sum_k w_k B_i(\theta_k)` are not orthogonal projections; use
    :meth:`reconstruct` to solve :math:`G c = m` for the coefficients of
    :math:`f(\theta) = \sum_j c_j B_j(\theta)`. Since :math:`G` is built from
    integrals over :math:`d\theta`, the reconstructed coefficients describe
    the density per radian.

    Parameters
    ----------
    surface : openmc.XCylinder, openmc.YCylinder, openmc.ZCylinder, or int
        The cylinder about which to take the expansion, or its ID
    knots : int or iterable of float
        Either the number of uniform intervals on :math:`[0, 2\pi]`, or
        strictly increasing angles in radians spanning exactly :math:`2\pi`.
        The first knot may be nonzero to rotate the basis.
    degree : int
        Spline degree
    filter_id : int or None
        Unique identifier for the filter

    Attributes
    ----------
    surface : int
        ID of the cylinder about which the expansion is taken
    knots : numpy.ndarray
    degree : int
    periodic : bool
        Always True
    basis : openmc._bspline.BSplineBasis
    id : int
    num_bins : int

    """

    def __init__(self, surface, knots=8, degree=3, filter_id=None):
        self.surface = surface
        if isinstance(knots, Integral) and not isinstance(knots, bool):
            cv.check_greater_than('number of knot intervals', knots, 0)
            knots = np.linspace(0.0, 2*np.pi, int(knots) + 1)
        super().__init__(knots, degree, True, filter_id)

    @property
    def periodic(self):
        return True

    @_BSplineFilter.knots.setter
    def knots(self, knots):
        cv.check_iterable_type('B-spline knots', knots, Real)
        arr = np.asarray(knots, dtype=float)
        if arr.size >= 2 and not np.isclose(arr[-1] - arr[0], 2*np.pi,
                                            rtol=1e-10, atol=0.0):
            raise ValueError('Circumferential B-spline knots must span '
                             'exactly 2*pi radians')
        _BSplineFilter.knots.__set__(self, knots)

    def __hash__(self):
        string = type(self).__name__ + '\n'
        string += '{: <16}=\t{}\n'.format('\tSurface', self.surface)
        string += self._param_string()
        return hash(string)

    def __repr__(self):
        string = type(self).__name__ + '\n'
        string += '{: <16}=\t{}\n'.format('\tSurface', self.surface)
        string += self._param_string()
        string += '{: <16}=\t{}\n'.format('\tID', self.id)
        return string

    def can_merge(self, other):
        return (super().can_merge(other) and self.surface == other.surface and
                self.degree == other.degree and
                np.array_equal(self._knots, other._knots))

    def merge(self, other):
        if not self.can_merge(other):
            msg = f'Unable to merge "{type(self)}" with "{type(other)}"'
            raise ValueError(msg)
        return type(self)(self.surface, self.knots, self.degree)

    def to_xml_element(self):
        """Return XML Element representing the filter.

        Returns
        -------
        element : lxml.etree._Element
            XML element containing circumferential B-spline filter data

        """
        element = self._base_xml_element()
        sub = ET.SubElement(element, 'surface')
        sub.text = str(self.surface)
        self._add_bspline_xml(element)
        return element

    @classmethod
    def from_xml_element(cls, elem, **kwargs):
        filter_id = int(get_text(elem, "id"))
        surface = int(get_text(elem, "surface"))
        degree = int(get_text(elem, "degree"))
        knots = [float(x) for x in get_text(elem, "knots").split()]
        return cls(surface, knots, degree, filter_id=filter_id)

    @classmethod
    def from_hdf5(cls, group, **kwargs):
        cls._check_hdf5_type(cls, group)
        filter_id = cls._hdf5_id(group)
        surface = int(group['surface'][()])
        degree = int(group['degree'][()])
        knots = np.asarray(group['knots'][()], dtype=float)
        return cls(surface, knots, degree, filter_id)
