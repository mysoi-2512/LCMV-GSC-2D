function [maxbeam,mhbw,Mhbw,e1,e2,wopt]=GSCBeamforming2D(M,N,phi,phi0,theta,theta0,g,sv,nv,view)
% GSC Beamforming using arbitrary array
% M: number of antenna elements
% N: number of snapshots
% phi: vector of all azimuth angles [deg.] (-180 < phi < 180) including
%      desired azimuth angle (phi0) and interference azimuth angles, for constraint matrix
% phi0: vector of desired azimuth angles [deg.]
% theta: vector of all elevation angles [deg.] (0 < theta < 90) including
%      desired elevation angle (theta0) and interference elevation angles, for constraint matrix
% theta0: vector of desired elevation angles [deg.]
% g: vector of beamforming gain
% sv: vector of signal variances (including desired signals(in phi0)and interferers
% nv: white noise variance
% view: plot all figures. if view==1 then plotting, if view==0 no plotting
%
% maxbeam=[maxa,maxe]:location of max beam-pattern (azimuth,elevation),[deg.], for highest peak 
% mhbw: min 3 dB beamwidth,[deg.]
% Mhbw: max 3 dB beamwidth,[deg.]
% e1: RMSE between desired signal and beamformer input signal
% e2: RMSE between desired signal and beamformer output signal
% wopt: vector of GSC beamforming weights
%
% Example: [maxbeam,mhbw,Mhbw,e1,e2,wopt]=GSCBeamforming2D(25,200,[0 90 -30],[0 90],[45 45 10],[45 45],[1 1 0],[1 1 1],0.5,1);
% (Updated 22 September 2024)
%
%tic

delta=0.5;% inter-element spacing over wavelength

d=length(phi);
% Define antenna array
[aar]=UniformArray2D(M,delta);
%aar=[0 delta 2*delta 3*delta 4*delta, 0 delta 2*delta 3*delta 4*delta, 0 delta 2*delta 3*delta 4*delta, 0 delta 2*delta 3*delta 4*delta, 0 delta 2*delta 3*delta 4*delta;...% x-direction
        %0 0 0 0 0,delta delta delta delta delta,2*delta 2*delta 2*delta 2*delta 2*delta,3*delta 3*delta 3*delta 3*delta 3*delta,4*delta 4*delta 4*delta 4*delta 4*delta;...%y-direction
        %0 0 0 0 0,0 0 0 0 0,0 0 0 0 0,0 0 0 0 0,0 0 0 0 0]; %z-direction

C=[];% Constraint matrix

A=[];
a=[1];
a0=[1];
U=[];
Utotal=zeros(N,M);
Mx=zeros(N,1);
Rs=zeros(M);%signal correlation matrix
if nv==0 
    nv1=0.00001;
else
    nv1=nv;
end;
noise=sqrt(nv1).*randn(1,N);%noise
Rn=nv1*eye(M);%noise correlation matrix

%Find steering vectors and correlation matices
for jj=1:d
    % vector of spatial frequencies
    omega=[-2*pi*cos(phi(jj)*pi/180)*sin(theta(jj)*pi/180);-2*pi*sin(phi(jj)*pi/180)*sin(theta(jj)*pi/180);-2*pi*cos(theta(jj)*pi/180)];
    for i=1:(M-1)
    a=[a exp(1j*transpose(aar(:,i))*omega)];%steering vector    
    %a=[a (1+0.1*randn(1,1))*exp(-1j*i*2*pi*delta*sin(phi(jj)*pi/180))];%imperfect steering vector
    end;   
C=[C,transpose(a)];% define constraint matrix
u=sqrt(sv(jj)).*randn(1,N);% N snapshots for jjth signal received at the first element,...
%...first element is reference point
U=[U,transpose(u)];% matrix of beamformer inputs
Mx=Mx+transpose(u+noise);% mixed beamformer inputs plus noise
uu=transpose(u+noise)*a;% N snapshots for jjth signal received at all M elements,...
%...it is outter product giving a NxM matrix
Utotal=Utotal+uu;
a=transpose(a);    
Rs=Rs+[a*sv(jj)*ctranspose(a)];
a=[1];
end;

% Find total correlation matrix
R=Rs+Rn;% total correlation matrix

Ca=null(ctranspose(C)); % a basis for the orthogonal complement of the space spanned by the columns of matrix C 

% Find fixed weighting vector component which satisfies the constraints
wq=C*pinv(ctranspose(C)*C)*transpose(g);

% Find (optimum) adjustable weighting vector component which is unaffected by the constraints
wao=pinv(ctranspose(Ca)*R*Ca)*ctranspose(Ca)*R*wq;

%----------------------
% Find optimum weight vector
%for i=1:(M-1)
    %a0=[a0 exp(-1j*i*2*pi*delta*sin(phi0*pi/180))];%steering vector for phi0
%end;
%a0=transpose(a0);
%wopt=(g*pinv(R)*a0)/(ctranspose(a0)*pinv(R)*a0)
%-----------------------

% Overall weighting vector
wopt=wq-Ca*wao;

%Plot beam-pattern
aa=[1];
ag=[];
agg=[];%array gain
r=0.5; %azimuth angle resolution, [deg.]
s=0.5; %elevation angle resolution, [deg.]

for k=1:360/r 
ph(k)=-180+k*r;  
for h=1:90/s
th(h)=0+h*s;
omegakh=[-2*pi*cos(ph(k)*pi/180)*sin(th(h)*pi/180);-2*pi*sin(ph(k)*pi/180)*sin(th(h)*pi/180);-2*pi*cos(th(h)*pi/180)];
for i=1:(M-1)
    %aa=[aa exp(-1j*i*2*pi*delta*sin(th(k)*pi/180))];%steering vector
    aa=[aa exp(1j*transpose(aar(:,i))*omegakh)];%steering vector 
end
aa=transpose(aa);
ag=[ag ctranspose(wopt)*aa];
aa=[1];
end
agg=[agg;ag];
ag=[];
end
agg=transpose(agg);

% Find the peak (max value) of beam-pattern
BT=abs(agg).^2;%Beam-pattern
MM=max(BT(:));%max values of beam-pattern
[xmax,ymax]=find(BT==MM);
maxa=ymax*r-180; %max azimuth angle corresponding to max value of beam-pattern
maxe=xmax*s+0; %max elevation angle corresponding to max value of beam-pattern
maxbeam=[maxa maxe];
%
% Determine error of azimuth/elevation angles corresponding to max value of
% beam-pattern for the highest peak
% 
%
% Find half of beam-pattern and 3dB beamwidth
Mh=MM/2;% half value of beam-pattern
[xh,yh]=find(BT>Mh-0.005 & BT<Mh+0.005);
ha=yh*r-180; %3dB azimuth angle corresponding to half value of beam-pattern
he=xh*s+0; %3dB elevation angle corresponding to half value of beam-pattern

hbw=[];% vector of 3dB beamwidth
ll=length(ha);
for i=1:ll
 hbw=[hbw, norm([maxa maxe]-[ha(i) he(i)])];   
end;
mhbw=min(hbw);%min 3dB beamwidth
Mhbw=max(hbw);%max 3dB beamwidth

% Determine RMSE for the first desired DoA
yy=[];
y=ctranspose(wopt)*transpose(Utotal);
yy=[yy,y];
k=find(phi==phi0(1));% Determine RMSE for the first desired DoA
e1=sqrt(sum((abs(Mx)-abs(U(:,k))).^2)/N);% RMSE between desired signal and input signal
e2=sqrt(sum((transpose(abs(yy))-abs(U(:,k))).^2)/N);% RMSE between desired signal and output signal

if view==1
    
Draw_Antarray_Structure(M,aar(1,:),aar(2,:))% Draw antenna array

figure;
%plot([-(180-r):r:180],(abs(ag).^2),'b','LineWidth',1.5);
mesh([-(180-r):r:180],[-(0-s):s:90],BT);
xlabel('Azimuth angle [degree]');ylabel('Elevation angle [degree]');zlabel('Beam pattern');title(['Beam pattern of 2D-GSC Beamformer. Number of antennas: ',num2str(M),'. Signal variance: ', num2str(sv), '. Noise variance: ', num2str(nv)]);
grid;

figure;
%plot([-(180-r):r:180],(abs(ag).^2),'b','LineWidth',1.5);
contour([-(180-r):r:180],[-(0-s):s:90],BT);hold;
scatter(ha,he,5,'m','filled');
scatter(maxa,maxe,8,'r','filled');hold
xlabel('Azimuth angle [degree]');ylabel('Elevation angle [degree]');zlabel('Beam pattern');title(['Contour of beam pattern for 2D-GSC Beamformer. Number of antennas: ',num2str(M),'. Signal variance: ', num2str(sv), '. Noise variance: ', num2str(nv)]);
grid;

%Plot beamformer output 
figure;
plot(abs(yy),'b','LineWidth',1.5);hold;
plot(abs(U(:,k)),'g--','LineWidth',2);
plot(abs(Mx),'r.-','LineWidth',1);hold
xlabel('Time samples');ylabel('Amplitude');title(['2D-GSC Beamformer output. Number of antennas: ',num2str(M),'. Signal variance: ', num2str(sv), '. Noise variance: ', num2str(nv)]);
legend('Beamformer output','Desired signal','Beamformer input');
grid;
end;
%toc