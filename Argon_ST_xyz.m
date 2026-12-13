function [X Z] = Argon_ST_xyz(d, xm, ym, zm, xe, ye, ze, magnification)
% xe, ye, ze are vectors containing the coordinates of the detectors
% xm, ym, zm are vectors containing the coordinates of the linear motors
% d is the normal distance of the center of rotation from the center of the mirror 
% X and Z are the coordinates at the target plane

Ne = length(xe);
N = length(xm(1,:)); % Number of motor positions, or time steps

X = zeros(Ne,N);
Z = zeros(Ne,N);

nTargetPlane = [0 -1 0]; % Normal of the target plane points to negative y-axis
targetPlane = [0 5 0]; % Target plane is at y = 5 m
mirrorCenter = [0 0 0.3611]; % Scanner mirror center point location;

% Location of the input rays. Only a single ray for each detector is 
% considered, and it goes through the center of the lens (Xa, Ya, Za).
xa = 0; 
ya = 0;
za = 0.0757; % Lens "center" coordinate
lensCenter = [xa ya za];

thRotation = 43.5*pi/180; % Rotation of the scanner mirror, it looks a bit down the range

% Two vectors on the plane of the mirror from the coordinates of the 
% ends of the shafts of the motors
P21 = [xm(2,:)-xm(1,:); ym(2,:)-ym(1,:); zm(2,:)-zm(1,:)];
P31 = [xm(3,:)-xm(1,:); ym(3,:)-ym(1,:); zm(3,:)-zm(1,:)];

% Cross product of the vectors P12, P13 gives a vector with direction of
% the normal of the mirror.
crossProduct = cross(P21,P31)';

% Rotating for the correct angle of the mirror.
crossProductr(:,2) = crossProduct(:,2)*cos(thRotation)-crossProduct(:,3)*sin(thRotation);
crossProductr(:,3) = crossProduct(:,2)*sin(thRotation)+crossProduct(:,3)*cos(thRotation);
crossProductr(:,1) = crossProduct(:,1);


%Normalization of the cross product gives the normal vector of the mirror
nMirror = (crossProductr./(sqrt(crossProductr(:,1).^2+crossProductr(:,2).^2+crossProductr(:,3).^2)*ones(1,3)));

for j = 1:Ne
    % Direction of the ray from the element 
%     na = [(xa-xe(j)) (ya-ye(j)) (za-(ze(j)+za))]./sqrt((xa-xe(j)).^2+(ya-ye(j)).^2+(za-(ze(j)+za)).^2);
    
    rayDirection(1) = -magnification*xe(j);
    rayDirection(2) = -magnification*ye(j);
    rayDirection(3) = -magnification*ze(j);%rs0(2)+ro(3);
     
    % Distance from the center of the Fresnel lens to the incident point on
    % the scanner mirror
    dLensMirror = (dot(nMirror,ones(N,1)*(mirrorCenter-lensCenter),2)+d)./dot(nMirror,ones(N,1)*rayDirection,2);
    mirrorIntersect = ones(N,1)*lensCenter+dLensMirror*rayDirection;
    
    % Directional vector of the reflected ray
    reflectedRayDirection = ones(N,1)*rayDirection-2*dot(ones(N,1)*rayDirection,nMirror,2)*ones(1,3).*nMirror;
    
    % Distance from the mirror to the target point
    dMirrorTarget = dot(ones(N,1)*nTargetPlane,ones(N,1)*targetPlane-mirrorIntersect,2)./dot(ones(N,1)*nTargetPlane,reflectedRayDirection,2);
    targetIntersect = mirrorIntersect+dMirrorTarget*ones(1,3).*reflectedRayDirection;
    
    % Coordinates at the target plane
    X(j,:) = targetIntersect(:,1);
    Z(j,:) = targetIntersect(:,3);
end