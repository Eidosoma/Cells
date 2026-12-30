// How near a press must come to a line or a cloud of points, as three.js r170 had it: the raycaster's threshold is taken in the object's own
// units, divided by its own scale. Later versions divide it by the scale of its whole place in the world, and a cell drawn small or large
// (a group's scale) is then felt from far beside it, or hardly at all: in E. coli to scale nearly every press found the membrane.
// src/three.js puts these in place of three.js's own; loops and separate segments are lines too.
//
// Copyright 2010-2024 three.js authors, MIT licence (settled/LICENSE).

import { Line, Matrix4, Points, Ray, Sphere, Vector3 } from "three";

const _vStart = new Vector3(), _vEnd = new Vector3(), _intersectPointOnRay = new Vector3(), _intersectPointOnSegment = new Vector3(), _position = new Vector3();
const _inverseMatrix = new Matrix4(), _ray = new Ray(), _sphere = new Sphere();

Line.prototype.raycast = function ( raycaster, intersects ) {

	const geometry = this.geometry;
	const matrixWorld = this.matrixWorld;
	const threshold = raycaster.params.Line.threshold;
	const drawRange = geometry.drawRange;

	// Checking boundingSphere distance to ray

	if ( geometry.boundingSphere === null ) geometry.computeBoundingSphere();

	_sphere.copy( geometry.boundingSphere );
	_sphere.applyMatrix4( matrixWorld );
	_sphere.radius += threshold;

	if ( raycaster.ray.intersectsSphere( _sphere ) === false ) return;

	//

	_inverseMatrix.copy( matrixWorld ).invert();
	_ray.copy( raycaster.ray ).applyMatrix4( _inverseMatrix );

	const localThreshold = threshold / ( ( this.scale.x + this.scale.y + this.scale.z ) / 3 );
	const localThresholdSq = localThreshold * localThreshold;

	const step = this.isLineSegments ? 2 : 1;

	const index = geometry.index;
	const attributes = geometry.attributes;
	const positionAttribute = attributes.position;

	if ( index !== null ) {

		const start = Math.max( 0, drawRange.start );
		const end = Math.min( index.count, ( drawRange.start + drawRange.count ) );

		for ( let i = start, l = end - 1; i < l; i += step ) {

			const a = index.getX( i );
			const b = index.getX( i + 1 );

			const intersect = checkLine( this, raycaster, _ray, localThresholdSq, a, b );

			if ( intersect ) {

				intersects.push( intersect );

			}

		}

		if ( this.isLineLoop ) {

			const a = index.getX( end - 1 );
			const b = index.getX( start );

			const intersect = checkLine( this, raycaster, _ray, localThresholdSq, a, b );

			if ( intersect ) {

				intersects.push( intersect );

			}

		}

	} else {

		const start = Math.max( 0, drawRange.start );
		const end = Math.min( positionAttribute.count, ( drawRange.start + drawRange.count ) );

		for ( let i = start, l = end - 1; i < l; i += step ) {

			const intersect = checkLine( this, raycaster, _ray, localThresholdSq, i, i + 1 );

			if ( intersect ) {

				intersects.push( intersect );

			}

		}

		if ( this.isLineLoop ) {

			const intersect = checkLine( this, raycaster, _ray, localThresholdSq, end - 1, start );

			if ( intersect ) {

				intersects.push( intersect );

			}

		}

	}

};

function checkLine( object, raycaster, ray, thresholdSq, a, b ) {

	const positionAttribute = object.geometry.attributes.position;

	_vStart.fromBufferAttribute( positionAttribute, a );
	_vEnd.fromBufferAttribute( positionAttribute, b );

	const distSq = ray.distanceSqToSegment( _vStart, _vEnd, _intersectPointOnRay, _intersectPointOnSegment );

	if ( distSq > thresholdSq ) return;

	_intersectPointOnRay.applyMatrix4( object.matrixWorld ); // Move back to world space for distance calculation

	const distance = raycaster.ray.origin.distanceTo( _intersectPointOnRay );

	if ( distance < raycaster.near || distance > raycaster.far ) return;

	return {

		distance: distance,
		// What do we want? intersection point on the ray or on the segment??
		// point: raycaster.ray.at( distance ),
		point: _intersectPointOnSegment.clone().applyMatrix4( object.matrixWorld ),
		index: a,
		face: null,
		faceIndex: null,
		barycoord: null,
		object: object

	};

}

Points.prototype.raycast = function ( raycaster, intersects ) {

	const geometry = this.geometry;
	const matrixWorld = this.matrixWorld;
	const threshold = raycaster.params.Points.threshold;
	const drawRange = geometry.drawRange;

	// Checking boundingSphere distance to ray

	if ( geometry.boundingSphere === null ) geometry.computeBoundingSphere();

	_sphere.copy( geometry.boundingSphere );
	_sphere.applyMatrix4( matrixWorld );
	_sphere.radius += threshold;

	if ( raycaster.ray.intersectsSphere( _sphere ) === false ) return;

	//

	_inverseMatrix.copy( matrixWorld ).invert();
	_ray.copy( raycaster.ray ).applyMatrix4( _inverseMatrix );

	const localThreshold = threshold / ( ( this.scale.x + this.scale.y + this.scale.z ) / 3 );
	const localThresholdSq = localThreshold * localThreshold;

	const index = geometry.index;
	const attributes = geometry.attributes;
	const positionAttribute = attributes.position;

	if ( index !== null ) {

		const start = Math.max( 0, drawRange.start );
		const end = Math.min( index.count, ( drawRange.start + drawRange.count ) );

		for ( let i = start, il = end; i < il; i ++ ) {

			const a = index.getX( i );

			_position.fromBufferAttribute( positionAttribute, a );

			checkPoint( _position, a, localThresholdSq, matrixWorld, raycaster, intersects, this );

		}

	} else {

		const start = Math.max( 0, drawRange.start );
		const end = Math.min( positionAttribute.count, ( drawRange.start + drawRange.count ) );

		for ( let i = start, l = end; i < l; i ++ ) {

			_position.fromBufferAttribute( positionAttribute, i );

			checkPoint( _position, i, localThresholdSq, matrixWorld, raycaster, intersects, this );

		}

	}

};

function checkPoint( point, index, localThresholdSq, matrixWorld, raycaster, intersects, object ) {

	const rayPointDistanceSq = _ray.distanceSqToPoint( point );

	if ( rayPointDistanceSq < localThresholdSq ) {

		const intersectPoint = new Vector3();

		_ray.closestPointToPoint( point, intersectPoint );
		intersectPoint.applyMatrix4( matrixWorld );

		const distance = raycaster.ray.origin.distanceTo( intersectPoint );

		if ( distance < raycaster.near || distance > raycaster.far ) return;

		intersects.push( {

			distance: distance,
			distanceToRay: Math.sqrt( rayPointDistanceSq ),
			point: intersectPoint,
			index: index,
			face: null,
			faceIndex: null,
			barycoord: null,
			object: object

		} );

	}

}
