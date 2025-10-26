function [aar]=UniformArray2D(M,delta)

% Define 2D Uniform Array with M = E x E elements (E is an integer) and inter-element spacing of
% delta.
x=0;
ax=[];
ay=zeros(1,sqrt(M));
az=zeros(1,M);
for i=1:sqrt(M)-1
    x=[x i*delta];
    ay=[ay i*delta*ones(1,sqrt(M))];
end;
for ii=1:sqrt(M)
    ax=[ax x]; % x-direction
end;

aar=[ax;ay;az];

plot(aar(1,:), aar(2,:), 'o');
xlabel('x'); ylabel('y');
axis equal;
grid on
